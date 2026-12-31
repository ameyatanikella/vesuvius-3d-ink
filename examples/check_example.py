"""Inspect the small OME-Zarr produced by the README smoke test."""

import argparse
import json
from pathlib import Path

import numpy as np
import zarr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    if not json.loads((args.path / "_ink" / "complete.json").read_text())["complete"]:
        raise ValueError("Incomplete job")
    group = zarr.open_group(str(args.path), mode="r")
    a = group["0"]
    if a.shape != (128, 128, 128) or a.dtype != np.uint8:
        raise ValueError("Expected a 256³ input and stride 2")
    ink = a[:]
    if ink[:32].any() or ink[96:].any():
        raise ValueError("Nonzero output outside requested z range")
    scored = ink[32:96]
    if scored.max() < 80 or scored.std() < 2:
        raise ValueError("Degenerate prediction")
    print(
        "Valid OME-Zarr, ROI range",
        int(scored.min()),
        int(scored.max()),
        "mean",
        round(float(scored.mean()), 4),
        "standard deviation",
        round(float(scored.std()), 4),
    )


if __name__ == "__main__":
    main()
