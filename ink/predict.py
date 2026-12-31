"""Reconstruct the ink field of a crop using only that crop's intensities."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from .direction import fibers, lines, orient, turn
from .geometry import Frame, basis, pool, recover, structure
from .spec import PLANES, SIDE, SPACING, SUPPORT, UNSURE, WIDTH


def normalize(a):
    """Per-slab 1-99% clipping with median/MAD scaling on a fixed subgrid."""
    flat = a[:, ::2, ::4, ::4].flatten(1)
    q = flat.sort(-1).values
    lo, med, hi = [
        q[:, round((q.shape[1] - 1) * f)][:, None, None, None] for f in (0.01, 0.5, 0.99)
    ]
    dev = (flat - med.reshape(-1, 1)).abs().median(-1).values[:, None, None, None] * 1.4826
    dev = torch.where(dev < 1.0e-3, flat.std(-1)[:, None, None, None].clamp_min(0.1), dev)
    return ((torch.maximum(lo, torch.minimum(a, hi)) - med) / dev).clamp(-10, 10)


def slab_geometry(f, width, device):
    """Evaluate ordered sheets, their partial derivatives and unit normals."""
    z = torch.as_tensor(f.h, device=device)
    h = F.interpolate(z[:, None], size=(width + 1, width + 1), mode="bicubic", align_corners=True)[
        :, 0
    ]
    a, b, c, d = h[:, :-1, :-1], h[:, :-1, 1:], h[:, 1:, :-1], h[:, 1:, 1:]
    dy = (c + d - a - b) * 0.5
    dx = (b + d - a - c) * 0.5
    mid = (a + b + c + d) * 0.25
    q = torch.arange(width, dtype=torch.float32, device=device) - (width - 1) * 0.5
    r = torch.as_tensor(f.R, device=device)
    base = (
        torch.as_tensor(f.center, device=device)
        + r[1] * q[None, :, None, None]
        + r[2] * q[None, None, :, None]
    )
    pos = base + mid[..., None] * r[0]
    normal = F.normalize(r[0] - dy[..., None] * r[1] - dx[..., None] * r[2], dim=-1)
    return pos, normal


def raycast(volume, pos, normals, sign):
    shifts = (
        torch.arange(-8, 9, device=volume.device, dtype=torch.float32)[None, :, None, None, None]
        * sign
    )
    q = pos[:, None] + normals[:, None] * shifts
    grid = q.flip(-1) * (2 / (SIDE - 1)) - 1
    # Reflection samples the current cube only, even if a ray passes its edge.
    return F.grid_sample(
        volume[None, None].expand(len(pos), -1, -1, -1, -1),
        grid,
        padding_mode="reflection",
        align_corners=True,
    )[:, 0]


def inverse_table(f):
    """Inverse physical depth on a two-voxel lattice, later interpolated on-device."""
    depth = np.arange(-192, 193, 2, dtype="f")
    h = f.h.cpu().numpy().reshape(len(f.depth), -1).T
    u = np.linspace(-1, 1, len(f.depth))
    inv = np.stack([np.interp(depth, row, u) for row in h], axis=1)
    return inv.reshape((len(depth), *f.h.shape[1:])).astype("f")


def grid_lookup(a, grid):
    return F.grid_sample(
        a[None, None], grid[None], mode="bilinear", padding_mode="border", align_corners=True
    )[0, 0]


def concentrate(pr, spacing):
    """Downweight a response if a stronger one occurs 12 voxels away on the same ray."""
    x = ((pr - 0.24) / 0.66).clamp(0, 1)
    distance = round(12 / spacing)
    padded = F.pad(x, (0, 0, 0, 0, distance, distance))
    side = torch.maximum(padded[: -2 * distance], padded[2 * distance :])
    return x * ((x + 0.09) / (torch.maximum(x, side) + 0.09))


def read_view(net, slab, positive, rotated):
    """Map both in-plane orientations back to the original grid."""
    first, second = ((-1,), (-2,)) if positive else ((), (-2, -1))
    flip = second if rotated else first
    x = slab.flip(flip) if flip else slab
    score = net(x).float().sigmoid()
    return score.flip(flip) if flip else score


@dataclass
class InkField:
    """Reader responses on one stack of surfaces."""

    frame: Frame
    face: int
    response: torch.Tensor

    def dense(self, stride=2, sharp=True, chunk=16):
        """Return central predictions and scalar blending weights on the CT lattice."""
        if stride not in (1, 2, 4):
            raise ValueError("Expected stride 1, 2 or 4")
        f = self.frame
        spacing = float(f.depth[1] - f.depth[0])
        response = concentrate(self.response, spacing) if sharp else self.response
        dev = response.device
        inverse = torch.as_tensor(inverse_table(f), device=dev)
        r = torch.as_tensor(f.R, device=dev)
        step = SUPPORT // stride
        axis = (torch.arange(step, device=dev, dtype=torch.float32) - (step - 1) / 2) * stride
        fade = ((SUPPORT / 2 - axis.abs()) / 59.0).clamp(0.004, 1.0)
        tangent = f.tangent[-1] - 0.5
        base = axis[None, :, None, None] * r[:, 1] + axis[None, None, :, None] * r[:, 2]
        result = []
        for i in range(0, step, chunk):
            transformed = axis[i : i + chunk, None, None, None] * r[:, 0] + base
            grid = transformed.flip(-1)
            grid[..., 0:2] /= float(f.tangent[-1])
            grid[..., 2] /= 192.0
            depth = grid_lookup(inverse, grid)
            grid[..., 0:2] *= float(f.tangent[-1] / tangent)
            # Shift by one native voxel along the signed sampling coordinate.
            # The same constant applies to all volumes and output strides.
            shift = self.face / float(f.depth[-1]) if sharp else 0.0
            grid[..., 2] = depth + shift
            ink = grid_lookup(response, grid)
            w = fade[i : i + chunk, None, None] * fade[None, :, None] * fade[None, None, :]
            for j in [0, 1]:
                w = w * ((tangent - 1.5 - grid[..., j].abs() * tangent) / 34).clamp(0.03, 1)
            w = w * ((1 - depth.abs()) * float(f.depth[-1]) / 27).clamp(0.1, 1)
            result.append(torch.stack([ink, w]))
        return torch.cat(result, 1).cpu().numpy()


@dataclass
class CropField:
    """All readings of one crop. Each entry of faces holds one field per surface stack."""

    score: float
    faces: list[list[InkField]]

    def dense(self, stride=2, sharp=True):
        """Average the stacks of a face, then keep the stronger face at every voxel."""
        merged = []
        for fields in self.faces:
            ink, w = np.stack([f.dense(stride, sharp) for f in fields], 1)
            total = w.sum(0)
            merged.append(np.stack([(ink * w).sum(0) / total, total / len(fields)]))
        ink, w = np.stack(merged, 1)
        return np.stack([ink.max(0), w.mean(0)])


@torch.inference_mode()
def predict_crop(nets, ct, batch=4, offset=None):
    """Produce the field of one native, cubic 256x256x256 CT crop.

    nets holds one network per surface stack. The first reads the smooth stack
    upright, the second reads the refined stack after a half turn.

    offset is the optional in-slice y, x displacement from the crop centre to the
    umbilicus. It affects only the choice of the written face, and through it the
    orientation of the text.
    """
    if ct.shape != (SIDE,) * 3:
        raise ValueError("Expected one 256^3 CT crop")
    if not np.issubdtype(ct.dtype, np.number) or not np.isfinite(ct).all():
        raise ValueError("CT must be finite and numeric")
    if batch < 1:
        raise ValueError("batch must be at least one")
    d = next(nets[0].parameters())
    vol = torch.as_tensor(ct.astype("f", copy=False), device=d.device)
    half = pool(vol[None])[0]
    tensor = structure(half)
    rotation = basis(tensor)
    angle, _, cue = fibers(half, tensor, rotation)
    score = orient(rotation[0], angle, cue, offset)
    first = 1 if score >= 0 else -1
    # A weak score means that the cues are faint or disagree, as on folded sheets.
    # Such a crop is read both ways.
    unsure = offset is not None and abs(score) < UNSURE
    faces = []
    for face in (first, -first) if unsure else (first,):
        axes = turn(rotation, lines(face, angle, cue))
        stacks = recover(half, tensor, axes, PLANES, SPACING, WIDTH)
        faces.append(
            [
                read_stack(net, vol, part(f, i, len(nets)), face, i == 1, batch)
                for i, (net, f) in enumerate(zip(nets, stacks, strict=True))
            ]
        )
    return CropField(score, faces)


def part(f, first, step):
    """Every step-th surface, so that two stacks sample alternating depths."""
    return replace(f, depth=f.depth[first::step], h=f.h[first::step])


def read_stack(net, vol, f, face, rotated, batch):
    """Run one network over all surfaces of a stack. No context from other crops enters."""
    dtype = next(net.parameters()).dtype
    pos, normals = slab_geometry(f, WIDTH, vol.device)
    scores = []
    for i in range(0, len(pos), batch):
        x = raycast(vol, pos[i : i + batch], normals[i : i + batch], face)
        scores.append(read_view(net, normalize(x)[:, None].to(dtype), face > 0, rotated))
    return InkField(f, face, torch.cat(scores))
