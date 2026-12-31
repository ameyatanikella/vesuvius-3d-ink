"""Estimate detector calls, uncompressed output and scratch storage before reading a scan."""

import argparse
import json
import math
from pathlib import Path

from .spec import HALO, STEP, SUPPORT


def span(low, high, size, stride):
    """Count all overlapping tiles for a half-open native interval, with stride rounding."""
    start = low // stride * stride
    stop = ((high + stride - 1) // stride) * stride
    first = max(0, (start - HALO) // STEP)
    last = min((size + STEP - 1) // STEP, (stop + HALO + STEP - 1) // STEP)
    return last - first


def plan(shape, z_range=None, stride=2, band=12, workers=1):
    if len(shape) != 3 or min(shape) < 1 or stride not in (1, 2, 4) or band < 1 or workers < 1:
        raise ValueError("Invalid planning options")
    d, h, w = map(int, shape)
    z0, z1 = map(int, z_range or (0, d))
    if not 0 <= z0 < z1 <= d:
        raise ValueError("Invalid z range")
    nz = span(z0, z1, d, stride)
    budget = [0] * workers
    index = 0
    peak = 0
    for y in range(0, h, STEP * band):
        ny = span(y, min(h, y + band * STEP), h, stride)
        for x in range(0, w, STEP * band):
            nx = span(x, min(w, x + band * STEP), w, stride)
            budget[index % workers] += nz * ny * nx
            peak = max(peak, min(3, nz) * ny * nx)
            index += 1
    bytes_per_field = 3 * (SUPPORT // stride) ** 3 + 256
    size = math.prod((n + stride - 1) // stride for n in shape)
    written = (
        ((z1 + stride - 1) // stride - z0 // stride)
        * ((h + stride - 1) // stride)
        * ((w + stride - 1) // stride)
    )
    return {
        "shape_zyx": [d, h, w],
        "z_range": [z0, z1],
        "stride": stride,
        "band": band,
        "bands": index,
        "max_crops": sum(budget),
        "max_crops_per_worker": budget,
        "peak_temp_field_gib_per_worker": round(peak * bytes_per_field / 2**30, 3),
        "full_array_gib": round(size / 2**30, 3),
        "requested_array_gib": round(written / 2**30, 3),
    }


def main():
    entries = json.loads((Path(__file__).resolve().parents[1] / "docs/volumes.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scroll", choices=sorted(entries))
    roi = p.add_mutually_exclusive_group()
    roi.add_argument("--z-range", nargs=2, type=int, metavar=("START", "STOP"))
    roi.add_argument("--highest-third", action="store_true")
    p.add_argument("--stride", type=int, choices=[1, 2, 4], default=2)
    p.add_argument("--band", type=int, default=12)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--seconds-per-crop", type=float, help="Optional measured time per nonempty crop"
    )
    args = p.parse_args()
    shape = entries[args.scroll]["shape_zyx"]
    if args.highest_third:
        args.z_range = [2 * shape[0] // 3, shape[0]]
    estimate = plan(shape, args.z_range, args.stride, args.band, args.workers)
    if args.seconds_per_crop is not None:
        if args.seconds_per_crop <= 0:
            p.error("Use a measured positive duration")
        estimate["nominal_longest_worker_hours_before_blank_skipping"] = round(
            max(estimate["max_crops_per_worker"]) * args.seconds_per_crop / 3600, 2
        )
    print(json.dumps(estimate, indent=2))


if __name__ == "__main__":
    main()
