"""Estimate the scroll centre per z-slice from a CT pyramid, for scans without a published file.

A sampled crop knows the orientation of its sheets, and its fiber texture hints at
which side is the written one. That side faces the scroll centre. One hint is weak,
but several hundred of them pin down a smooth curve through the scan. The result is
an ordinary umbilicus file. The detector never sees anything else from this step.
"""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import torch
import zarr

from .direction import fibers
from .geometry import basis, structure
from .stream import open_store

CELL = 256
# Learned from the seven public umbilicus files, below two thirds of each scan's height.
# ALIGNMENT: relative frequency of |cos| between a sheet normal and the centre direction.
# TRUST: probability that the fiber hint is right, by its strength.
ALIGNMENT = np.array([0.31, 0.332, 0.307, 0.432, 0.507, 0.665, 0.894, 1.2, 1.552, 3.801])
TRUST = np.array([0.624, 0.729, 0.857, 0.931, 0.951, 0.98, 0.962])
STRENGTH = np.array([0.0, 0.004, 0.008, 0.014, 0.022, 0.032, 0.045, 9.0])


@lru_cache(8)
def level(path, index):
    """Open one resolution level of a local or public OME-Zarr."""
    return zarr.open(open_store(path), mode="r")[str(index)]


def plan(mask, layers, per_layer, seed=3):
    """Choose crops filled with papyrus, on evenly spaced layers. mask is level five > 0."""
    n = [d // 8 for d in mask.shape]
    full = mask[: n[0] * 8, : n[1] * 8, : n[2] * 8].reshape(n[0], 8, n[1], 8, n[2], 8)
    full = full.mean((1, 3, 5)) > 0.7
    area = full.sum((1, 2))
    # Thin layers at either end show the scan holder or a few loose flakes.
    rows = np.where(area >= max(12, np.median(area[area > 0]) / 4))[0] if area.any() else []
    if len(rows) < 3:
        raise ValueError("Too little papyrus to locate a centre")
    rng = np.random.default_rng(seed)
    keys = []
    for z in np.unique(np.round(np.linspace(rows[0] + 1, rows[-1] - 1, layers)).astype(int)):
        cells = np.argwhere(full[z])
        cells = cells[rng.permutation(len(cells))[:per_layer]]
        keys += [(int(z), int(y), int(x)) for y, x in cells]
    return keys


def vote(path, key):
    """Return crop centre z, y, x, the sheet normal's y, x part signed by fibers, and strength."""
    side = CELL // 2
    region = tuple(slice(i * side, (i + 1) * side) for i in key)
    a = np.asarray(level(path, 1)[region]).astype("f")
    if a.shape != (side,) * 3 or (a > 0).mean() < 0.4 or a.std() < 2:
        return None
    torch.set_num_threads(1)
    half = torch.from_numpy(a)
    tensor = structure(half)
    rotation = basis(tensor)
    angle, _, cue = fibers(half, tensor, rotation)
    # The cue says nothing about the face if the fiber grid lies at 45 degrees.
    hint = cue * math.cos(2 * angle)
    normal = rotation[0, 1:]
    length = np.linalg.norm(normal)
    if length <= 0.35:
        return None
    return [
        *(i * CELL + (CELL - 1) / 2 for i in key),
        *(np.sign(hint) * normal / length),
        abs(hint),
    ]


def solve(votes, size, step=128, drift=250.0, tightness=0.35, weight=0.25):
    """Exact dynamic programme over a grid of centres, one per sampled layer."""
    votes = np.asarray(votes)
    zs = np.unique(votes[:, 0])
    axes = [np.arange(step / 2, n, step) for n in size]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    table = []
    for z in zs:
        v = votes[votes[:, 0] == z]
        d = grid[None] - v[:, None, None, 1:3]
        r = np.linalg.norm(d, axis=-1)
        c = (d * v[:, None, None, 3:5]).sum(-1) / np.maximum(r, 1)
        near = np.clip(r / 600, 0, 1)
        right = TRUST[np.digitize(v[:, 5], STRENGTH) - 1][:, None, None]
        # A few votes are wrong for reasons unrelated to their strength.
        side = np.where(c > 0, right, 1 - right)
        score = np.log(0.96 * (near * side + (1 - near) * 0.5) + 0.02)
        bins = np.minimum((np.abs(c) * len(ALIGNMENT)).astype(int), len(ALIGNMENT) - 1)
        score = score + weight * near * np.log(ALIGNMENT)[bins]
        # Keep the centre inside the papyrus.
        middle = v[:, 1:3].mean(0)
        half = (np.percentile(v[:, 1:3], 95, 0) - np.percentile(v[:, 1:3], 5, 0)) / 2
        prior = (((grid - middle) / (tightness * np.maximum(half, step))) ** 2).sum(-1)
        table.append(score.sum(0) - 0.5 * prior)
    dy, dx = [(a[:, None] - a[None]) ** 2 for a in axes]
    best, back = table[0], []
    for i in range(1, len(zs)):
        width = 2 * drift**2 * max(1.0, (zs[i] - zs[i - 1]) / 1000)
        a = best[:, None, :] - dx[None] / width
        jx = a.argmax(2)
        b = a.max(2)[None] - dy[:, :, None] / width
        jy = b.argmax(1)
        best = b.max(1) + table[i]
        back.append((jy, jx))
    i, j = np.unravel_index(best.argmax(), best.shape)
    path = [(i, j)]
    for jy, jx in back[::-1]:
        p = jy[i, j]
        i, j = p, jx[p, j]
        path.append((i, j))
    return np.array([[z, axes[0][a], axes[1][b]] for z, (a, b) in zip(zs, path[::-1])])


def agreement(votes, points):
    """Share of fiber hints that point toward the fitted centre."""
    votes = np.asarray(votes)
    c = np.stack([np.interp(votes[:, 0], points[:, 0], points[:, i]) for i in (1, 2)], 1)
    return float((((c - votes[:, 1:3]) * votes[:, 3:5]).sum(1) > 0).mean())


def estimate(path, layers=14, per_layer=56, workers=None):
    path = str(path)
    keys = plan(np.asarray(level(path, 5)[:]) > 0, layers, per_layer)
    with ProcessPoolExecutor(workers or min(8, os.cpu_count() or 1)) as pool:
        votes = [v for v in pool.map(partial(vote, path), keys, chunksize=4) if v]
    return solve(votes, level(path, 0).shape[1:]), votes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", help="Local or public OME-Zarr with levels 0, 1 and 5")
    p.add_argument("output", type=Path, help="New umbilicus JSON file")
    p.add_argument("--layers", type=int, default=14)
    p.add_argument("--per-layer", type=int, default=56)
    p.add_argument("--workers", type=int)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output file already exists.")
    points, votes = estimate(args.input, args.layers, args.per_layer, args.workers)
    share = agreement(votes, points)
    result = {
        "control_points": [{"x": x, "y": y, "z": z} for z, y, x in points.tolist()],
        "metadata": {
            "estimated": True,
            "method": "ink.umbilicus",
            "source_volume": str(args.input),
            "layers": args.layers,
            "per_layer": args.per_layer,
            "votes": len(votes),
            "fiber_agreement": round(share, 4),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(f"Wrote {args.output} from {len(votes)} crops, fiber agreement {share:.3f}")


if __name__ == "__main__":
    main()
