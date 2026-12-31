"""Recover a curved stack of papyrus layers from one CT cube.

A structure tensor gives a first estimate of every layer's slope. The cube is then
resampled along those layers, where papyrus is nearly flat, and the remaining slope
is measured with a window that is long along the sheet and short across it.
Nothing outside the cube is read. Everything runs on the device of the input.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F


@lru_cache(64)
def kernel(sigma, device):
    r = max(1, int(3 * sigma + 0.5))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).to(device)


def blur(x, sigma):
    """Separable Gaussian on [C, D, H, W] with replicated borders. One sigma or three."""
    y = x[:, None]
    for axis, s in enumerate((sigma,) * 3 if np.isscalar(sigma) else sigma):
        if s <= 0:
            continue
        k = kernel(round(float(s), 4), x.device)
        shape, pad = [1, 1, 1], [0] * 6
        shape[axis] = len(k)
        pad[4 - 2 * axis] = pad[5 - 2 * axis] = len(k) // 2
        y = F.conv3d(F.pad(y, pad, mode="replicate"), k.reshape(1, 1, *shape))
    return y[:, 0]


def pool(x):
    """Average 2x2x2 cells of [C, D, H, W]."""
    return F.avg_pool3d(x[:, None], 2)[:, 0]


def difference(x, axis, step=1.0):
    """Central differences with one-sided ends, matching numpy.gradient."""
    n = x.shape[axis]
    middle = (x.narrow(axis, 2, n - 2) - x.narrow(axis, 0, n - 2)) * 0.5
    first = x.narrow(axis, 1, 1) - x.narrow(axis, 0, 1)
    last = x.narrow(axis, n - 1, 1) - x.narrow(axis, n - 2, 1)
    return torch.cat([first, middle, last], axis) / step


def percentile(x, q):
    """By sorting a flattened sample, which is deterministic on every backend."""
    v = x.flatten().sort().values
    return v[round((len(v) - 1) * q)]


def sample(volume, index):
    """Trilinear lookup of [C, D, H, W] at fractional indices [..., 3] in z, y, x order."""
    size = torch.tensor(volume.shape[1:], device=volume.device, dtype=torch.float32)
    grid = (index / (size - 1) * 2 - 1).flip(-1).reshape(1, 1, -1, index.shape[-2], 3)
    out = F.grid_sample(volume[None], grid, padding_mode="border", align_corners=True)
    return out[0].reshape(volume.shape[0], *index.shape[:-1])


@lru_cache(32)
def cosine(n, device):
    """Orthonormal DCT-II matrix. Dense products are fastest at these sizes."""
    k = np.arange(n)[:, None]
    m = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * np.arange(n)[None] + 1) * k / (2 * n))
    m[0] /= np.sqrt(2.0)
    return torch.tensor(m, dtype=torch.float32, device=device)


def transform(x, inverse=False):
    a, b, c = (cosine(n, x.device) for n in x.shape)
    if inverse:
        a, b, c = a.T, b.T, c.T
    y = b @ (a @ x.flatten(1)).reshape(x.shape)
    return y @ c.T


@lru_cache(32)
def spectrum(shape, device):
    e = [
        torch.tensor(2.0 - 2.0 * np.cos(np.arange(n) * np.pi / n), dtype=torch.float32)
        for n in shape
    ]
    plane = e[1][None, :, None] + e[2][None, None, :]
    return e[0][:, None, None].to(device), plane.to(device)


def integrate(su, sv, step, spacing, stiffness, screen):
    """Displacement whose in-plane gradient best matches the slopes, with free edges.

    Least squares with penalties on differences between neighbouring layers and on
    overall displacement. The problem is diagonal in the cosine basis.
    """
    b = torch.zeros_like(su)
    a = (su[:, 1:] + su[:, :-1]) * (step * 0.5)
    b[:, 1:] += a
    b[:, :-1] -= a
    a = (sv[:, :, 1:] + sv[:, :, :-1]) * (step * 0.5)
    b[:, :, 1:] += a
    b[:, :, :-1] -= a
    dz, dxy = spectrum(tuple(b.shape), b.device)
    scale = dxy + stiffness * (step / spacing) ** 2 * dz + screen
    return transform(transform(b) / scale, inverse=True)


def monotone(h):
    """Average of the smallest nondecreasing majorant and the largest minorant."""
    down = torch.cummin(h.flip(0), 0).values.flip(0)
    return 0.5 * (torch.cummax(h, 0).values + down)


def matrix(t):
    a, b, c, d, e, f = t.unbind(0)
    return torch.stack([a, b, c, b, d, e, c, e, f], -1).reshape(*a.shape, 3, 3)


def structure(half):
    """Smoothed structure tensor of the 2x pooled cube on four-voxel cells."""
    v = blur(half[None], 1.2)[0]
    g = [difference(v, i) for i in range(3)]
    energy = sum(t * t for t in g)
    # Limit the influence of bright particles.
    bound = percentile(energy[::5, ::5, ::5], 0.95)
    w = torch.clamp(torch.clamp(bound * 1.5, min=1.0) / (energy + 1e-5), max=1.0)
    if (half[::4, ::4, ::4] == 0).float().mean() > 0.02:
        # Ignore the artificial edge of the scan mask.
        inside = (half > 0).float()[None, None]
        w = w * (F.avg_pool3d(inside, 5, 1, 2, count_include_pad=False)[0, 0] > 0.98)
    parts = torch.stack([w * g[i] * g[j] for i in range(3) for j in range(i, 3)])
    return blur(pool(parts), 1.5)


def basis(S):
    """Mean layer normal at the cube centre, then two tangent axes, the first nearest to z."""
    n = S.shape[-1]
    ax = (torch.arange(n, device=S.device, dtype=torch.float32) + 0.5) / n - 0.5
    r2 = ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None] ** 2
    trace = S[0] + S[3] + S[5]
    w = torch.exp(-13.0 * r2) / (trace + trace.mean() * 0.15 + 1e-6)
    m = matrix((S * w).flatten(1).sum(1)).cpu().double().numpy()
    normal = np.linalg.eigh(m)[1][:, -1]
    if normal[np.abs(normal).argmax()] < 0:
        normal = -normal
    reference = np.array([1.0, 0, 0]) if abs(normal[0]) < 0.93 else np.array([0.0, 1, 0])
    x = np.cross(normal, reference)
    x /= np.linalg.norm(x)
    return np.stack([normal, np.cross(x, normal), x]).astype("f")


def local_normals(A, axis):
    """Leading direction of each tensor by power iteration, pulled weakly toward the mean axis."""
    n = axis.expand(*A.shape[:-2], 3)
    trace = A.diagonal(dim1=-2, dim2=-1).sum(-1)
    for _ in range(4):
        n = (A @ n[..., None])[..., 0] + 0.06 * trace[..., None] * axis
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return n


def slopes(S, q, R):
    """Height change per voxel along both tangent axes at native positions q."""
    o = local_normals(matrix(sample(S, (q - 1.5) * 0.25)), R[0]) @ R.T
    s = -o[..., 1:] / o[..., :1].clamp_min(0.58)
    return s * ((o[..., :1] - 0.25) * 3).clamp(0, 1)


def center_grid(n, step):
    return (np.arange(n, dtype="f") - (n - 1) * 0.5) * step


@dataclass
class Frame:
    """Layer heights h[layer, u, v] in voxels along R[0], on a regular tangent grid."""

    center: np.ndarray
    R: np.ndarray
    depth: np.ndarray
    tangent: np.ndarray
    h: torch.Tensor

    def pos(self):
        h = self.h.cpu().numpy()
        return (
            self.center
            + h[..., None] * self.R[0]
            + self.tangent[None, :, None, None] * self.R[1]
            + self.tangent[None, None, :, None] * self.R[2]
        )


def move(H, shift, step):
    """Read each column of a height stack at a displaced layer index."""
    n = len(H)
    g = torch.arange(n, device=H.device, dtype=torch.float32)[:, None, None] + shift / step
    lo = g.floor().clamp(0, n - 2)
    a, b = (torch.gather(H, 0, lo.long() + i) for i in (0, 1))
    frac = g - lo
    inside = frac.clamp(0, 1)
    return monotone(a + (b - a) * inside + (frac - inside) * step)


def recover(half, S, rotation, layers=79, spacing=3.0, width=256, passes=4):
    """Fit layer stacks in the given axes. half is the 2x pooled cube, S its tensor.

    Returns two estimates on the same grid. The first follows the tensor field and is
    smooth. The second follows sharp bends more closely.
    """
    device = half.device
    center = half.shape[0] - 0.5
    R = torch.as_tensor(rotation, device=device)

    def grids(n, step, nu):
        d, t = center_grid(n, step), center_grid(nu, width / (nu - 1))
        return torch.tensor(d, device=device), torch.tensor(t, device=device)

    # First estimate on a coarse grid, straight from the tensor field.
    d, t = grids(40, 6.0, 33)
    flat = center + t[:, None, None] * R[1] + t[None, :, None] * R[2]
    rest = d[:, None, None]
    h = rest.expand(-1, 33, 33).clone()
    for i in range(5):
        s = slopes(S, flat[None] + h[..., None] * R[0], R)
        u = integrate(s[..., 0], s[..., 1], width / 32, 6.0, 0.7 if i == 0 else 0.15, 0.003)
        if i:
            u = 0.8 * u + 0.2 * (h - rest)
        # Keep neighbouring layers ordered, even at folds.
        h = monotone(u + 0.65 * rest) + 0.35 * rest

    # Refine on a denser grid by measuring the slope that remains along the current layers.
    # The coarse stack ends at +-117 voxels. Its outer planes serve for +-118.
    dw, nw, nu = 2.0, 119, width // 4 + 1
    _, t = grids(nw, dw, nu)
    H = F.interpolate(h[None, None], size=(nw, nu, nu), mode="trilinear", align_corners=True)[0, 0]
    flat = center + t[:, None, None] * R[1] + t[None, :, None] * R[2]
    coarse = H
    smooth = blur(half[None], 0.7)
    for _ in range(passes):
        index = (flat[None] + H[..., None] * R[0] - 0.5) * 0.5
        f = sample(smooth, index)[0]
        gw, gu, gv = difference(f, 0, dw), difference(f, 1, 4.0), difference(f, 2, 4.0)
        energy = gw * gw + gu * gu + gv * gv
        # Repeated border values would bend the layers outside the cube.
        inside = ((index > 1) & (index < len(half) - 2)).all(-1)
        bound = percentile(energy[::3, ::3, ::3][inside[::3, ::3, ::3]], 0.95)
        weight = torch.clamp(bound / (energy + 1e-6), max=1.0) * inside
        products = torch.stack([gw * gw, gw * gu, gw * gv]) * weight
        ww, wu, wv = blur(products, (4 / dw, 18 / 4.0, 18 / 4.0))
        ww = ww + 0.05 * bound + 1e-6
        H = move(H, integrate(-wu / ww, -wv / ww, 4.0, dw, 0.02, 0.0004), dw)

    z = center_grid(layers, spacing)
    g = np.clip((z + (nw - 1) * dw / 2) / dw, 0, nw - 1.001)
    lo = torch.tensor(np.floor(g).astype(np.int64), device=device)
    frac = torch.tensor((g - np.floor(g)).astype("f"), device=device)[:, None, None]
    stacks = [x[lo] * (1 - frac) + x[lo + 1] * frac for x in (coarse, H)]
    c = np.full(3, center, dtype="f")
    return tuple(Frame(c, rotation, z, t.cpu().numpy(), x) for x in stacks)
