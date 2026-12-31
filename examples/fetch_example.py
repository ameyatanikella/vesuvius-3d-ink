"""Assemble a 256³ PHerc. 211 crop from 27 public CT chunks (54 MiB over HTTPS)."""

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHA256 = "50954167eb21e09e816b95d139c7970e9d96e25cba6d691cb5dad2ce3c7ce157"
CENTER_TILE = np.array([60, 29, 22])
ORIGIN = CENTER_TILE * 128 - 64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New .npy path")
    parser.add_argument("--cache", type=Path, help="Optional cache of 128³ chunks named Z_Y_X.raw")
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Output file already exists.")
    if args.cache:
        args.cache.mkdir(exist_ok=True, parents=True)
    info = json.loads((ROOT / "docs/volumes.json").read_text())["PHerc0211"]
    cube = np.empty((256,) * 3, "u1")

    def read(delta):
        key = CENTER_TILE + delta
        cache = args.cache / ("_".join(map(str, key)) + ".raw") if args.cache else None
        if cache and cache.is_file():
            data = cache.read_bytes()
        else:
            url = info["url"] + "/0/" + "/".join(map(str, key))
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(url, timeout=90) as response:
                        data = response.read()
                    if len(data) != 128**3:
                        raise OSError("Unexpected CT chunk length.")
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            if cache:
                cache.write_bytes(data)
        block = np.frombuffer(data, "u1").reshape((128,) * 3)
        offset = key * 128 - ORIGIN
        lo = np.maximum(offset, 0)
        hi = np.minimum(offset + 128, 256)
        cube[tuple(map(slice, lo, hi))] = block[tuple(map(slice, lo - offset, hi - offset))]

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(read, product([-1, 0, 1], repeat=3)))
    if hashlib.sha256(cube.tobytes()).hexdigest() != SHA256:
        raise ValueError("Example input checksum failed. Verify the CT source and cache.")
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open("xb") as f:
        np.save(f, cube, allow_pickle=False)
    print(
        "Wrote",
        args.destination,
        "at raw zyx origin",
        ORIGIN.tolist(),
        "voxel size",
        info["pitch_um"],
        "µm",
    )


if __name__ == "__main__":
    main()
