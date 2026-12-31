"""Check CT-only inference on one fixed interior cube of each original prize scan."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ink.spec import HALO, SIDE, STEP, SUPPORT, VERSION
from ink.stream import atomic_json, encode

from .input import BASE, Tiles, filename, octants, safe_get


def locations():
    scans = json.loads((BASE.parent / "docs" / "volumes.json").read_text())
    for scroll, entry in scans.items():
        shape = np.array(entry["shape_zyx"])
        # A fixed fraction per axis chosen before inspecting predictions.
        key = np.rint(shape * np.array([0.81, 0.5, 0.58]) / 128).astype(int) - 1
        if key[0] * 128 <= 2 * shape[0] / 3 or np.any((key + 2) * 128 > shape):
            raise ValueError("Unexpected volume bounds")
        if SIDE * entry["pitch_um"] > 2500 or entry["chunks_zyx"] != [128] * 3:
            raise ValueError("Unexpected CT metadata")
        yield scroll, entry, tuple(map(int, key))


def read_cube(cache, scroll, entry, key, offline=False):
    folder = cache / scroll
    if not offline:
        folder.mkdir(exist_ok=True, parents=True)
        for k in octants(key):
            p = folder / (filename(k) + ".raw")
            if not p.is_file():
                url = entry["url"] + "/0/" + "/".join(map(str, k))
                tmp = p.with_suffix(".part")
                tmp.write_bytes(safe_get(url, size=128**3))
                tmp.replace(p)
    x = Tiles(folder).aligned_crop(key)
    hashes = json.loads((BASE / "smoke-inputs.json").read_text())
    if hashlib.sha256(x.tobytes()).hexdigest() != hashes[scroll]:
        raise ValueError("Unrecognized CT data for " + scroll)
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--offline", action="store_true", help="Never download missing data")
    a = parser.parse_args()
    import torch

    from ink.center import Umbilicus
    from ink.predict import predict_crop
    from ink.weights import load_readers

    device = a.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.manual_seed(0)
    nets = load_readers(device)
    results = {}
    for scroll, entry, key in locations():
        ct = read_cube(a.cache, scroll, entry, key, a.offline)
        row = {
            "origin_zyx": [128 * i for i in key],
            "nonzero_fraction": round(float((ct != 0).mean()), 5),
        }
        if np.ptp(ct) == 0:
            row["status"] = "constant input, skipped"
        else:
            centre = Umbilicus.read(BASE.parent / "umbilicus" / (scroll + ".json"))
            with torch.inference_mode():
                field = predict_crop(nets, ct, a.batch, centre.offset(128 * np.array(key) + 127.5))
                dense = encode(field.dense(2))
            # Every voxel of a scan lies in the core of one tile, so the core needs usable
            # weights. In the corners of the margin they may round to zero when stored.
            core = (slice(HALO // 2, (HALO + STEP) // 2),) * 3
            if dense.shape != (SUPPORT // 2,) * 3 or np.any(dense["weight"][core] <= 0):
                raise ValueError("Invalid field")
            row.update(
                status="finite",
                p50_p95_p99=np.rint(np.percentile(dense["prob"], [50, 95, 99]))
                .astype(int)
                .tolist(),
            )
        results[scroll] = row
        print(scroll, row, flush=True)
    a.output.mkdir(exist_ok=True, parents=True)
    atomic_json(
        a.output / "smoke.json",
        {"model": VERSION, "device": device, "batch": a.batch, "scans": results},
    )


if __name__ == "__main__":
    main()
