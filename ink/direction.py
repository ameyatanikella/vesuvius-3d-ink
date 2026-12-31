"""Decide which way to read the sheets in a crop, and which way their text runs.

Papyrus is two layers of fibers at right angles. On the written face they run along
the lines of text, on the back across them. The fiber grid therefore shows the
direction of the lines up to a quarter turn, and the face settles the quarter turn.
"""

import math

import numpy as np
import torch

from .geometry import blur, difference, local_normals, matrix, percentile, pool


def fibers(half, S, rotation):
    """Measure the fiber grid of one crop, from its 2x pooled cube and structure tensor.

    Returns angle, coherence and cue. The angle, within 45 degrees, turns the second
    axis of the rotation toward the third until both follow the fibers. The cue is
    positive if the written face looks along the first axis, given that lines of text
    run along the turned third axis. It changes sign if they run along the second.
    """
    R = torch.as_tensor(rotation, device=half.device)
    coarse = local_normals(matrix(S), R[0])
    n = coarse.permute(3, 0, 1, 2)
    fine = n
    for axis in (1, 2, 3):
        fine = fine.repeat_interleave(2, axis)
    # Carry the tangent axes onto each local sheet.
    along = (fine * R[1][:, None, None, None]).sum(0)
    u = R[1][:, None, None, None] - along * fine
    u = u / u.norm(dim=0).clamp_min(1e-6)
    v = torch.linalg.cross(fine, u, dim=0)
    smooth = blur(half[None], 0.6)[0]
    g = torch.stack([difference(smooth, i) for i in range(3)])
    power = (g * g).sum(0)
    limit = percentile(power[::4, ::4, ::4], 0.95)
    a, b = (g * u).sum(0), (g * v).sum(0)
    scale = 1 / (power + 0.1 * limit + 1e-5)
    # Twice the angle of each tangential gradient, as a vector.
    double = torch.stack([(a * a - b * b) * scale, 2 * a * b * scale])
    p, q = blur(double, 1.0)[:, 6:-6:2, 6:-6:2, 6:-6:2].cpu().double()
    size = torch.hypot(p, q)
    # Double once more, so that both fiber directions vote for the same grid.
    x = ((p * p - q * q) / (size + 1e-9)).sum().item()
    y = (2 * p * q / (size + 1e-9)).sum().item()
    angle = math.atan2(y, x) / 4
    coherence = math.hypot(x, y) / max(size.sum().item(), 1e-9)
    # Which family lies behind a boundary that is entered along the first axis?
    c, s = pool(double)
    family = c * math.cos(2 * angle) + s * math.sin(2 * angle)
    boundary = pool((power * torch.clamp(limit / (power + 1e-5), max=1.0))[None])[0]
    entry = sum(difference(boundary, i) * n[i] for i in range(3))
    inner = np.s_[3:-3, 3:-3, 3:-3]
    f, e = family[inner], entry[inner]
    cue = ((f * e).mean() / (f.std() * e.std() + 1e-5)).item()
    return angle, coherence, cue


def orient(axis, angle, cue, offset=None):
    """Score the two ways to read the sheets. Read along the axis if it is positive.

    axis is the unit sheet normal in z, y, x order and offset the in-slice y, x
    displacement from the crop centre to the umbilicus. The written face of a rolled
    sheet looks toward the centre, so the cosine between the two leads. The fibers
    add to it, or decide alone without an umbilicus. Their vote assumes that lines are
    turned by less than 45 degrees and is least certain there.
    """
    score = cue
    if offset is not None:
        length = float(np.hypot(*offset))
        lean = float(np.dot(axis[1:], offset)) / length if length > 1 else 0.0
        score = lean + 10.0 * min(max(cue, -0.03), 0.03) * math.cos(2 * angle)
    return score if score else 1e-9


def lines(face, angle, cue):
    """Turn of the tangent axes that puts image rows along the text, for a given face."""
    # The cue tells lines from columns. A faint cue leaves text upright.
    if face * cue + 0.008 * math.cos(2 * angle) < 0:
        angle -= math.copysign(math.pi / 2, angle)
    return angle


def turn(rotation, angle):
    """Rotate the two tangent axes about the sheet normal."""
    c, s = math.cos(angle), math.sin(angle)
    n, u, v = rotation
    return np.stack([n, c * u + s * v, c * v - s * u]).astype("f")
