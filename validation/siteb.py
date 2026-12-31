"""Compare a finished volume with the Greek Library Team's published PHerc. 358 reading."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from .input import manifest, safe_get
from .render import panel, save_depth
from .windings import check_schedule, project, read_tiles


def reference(cfg, cache):
    directory = cache / "references" / cfg["scroll"]
    directory.mkdir(parents=True, exist_ok=True)
    for name, info in cfg["references"].items():
        f = directory / name
        if not f.exists():
            f.write_bytes(safe_get(info["url"], digest=info["sha256"]))
        elif hashlib.sha256(f.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError("Unrecognized reference file " + name)
    meta = json.loads((directory / "meta.json").read_text())
    if meta["scale"] != [0.25, 0.25] or not cfg["volume"].endswith(meta["target_volume"]):
        raise ValueError("Incompatible Site B scan or mesh")
    y, x, h, w = cfg["window_yxhw"]
    p = np.stack([tifffile.imread(directory / (c + ".tif")) for c in "zyx"], -1).astype("f")
    n = np.cross(*np.gradient(p, axis=(0, 1)))
    length = np.linalg.norm(n, axis=-1)
    n /= np.maximum(length, 1.0e-6)[..., None]
    g = (p > 0).all(-1) & (length > 1) & (length < 64)
    box = np.s_[y // 4 : (y + h) // 4, x // 4 : (x + w) // 4]
    p, n, g = [t[box].copy() for t in (p, n, g)]
    if g.sum() != cfg["points"]:
        raise ValueError("Unexpected valid point count")
    # The published display starts at chart (700,1180) with a 60-pixel margin.
    # The X5c authors render the off-sheet background as RGB (228,231,236).
    yy, xx = y - 700 + 60, x - 1180 + 60
    png = next(t for t in cfg["references"] if t.endswith(".png"))
    with Image.open(directory / png) as im:
        if im.size != (3400, 2850):
            raise ValueError("Unexpected Site B display dimensions")
        color = np.asarray(im.convert("RGB"))[yy : yy + h : 4, xx : xx + w : 4].copy()
    ref_valid = np.ptp(color, axis=-1) == 0
    ref = 1.0 - color[..., 0].astype("f") / 255.0
    return p, n, g, ref, ref_valid


def score(field, reference, offsets, keep):
    # Pearson r on every valid vertex, with no per-model exclusion of low scores.
    result = {"vertices": int(keep.sum())}
    for k in (0, 2, 4, 6):
        slab = field[np.abs(offsets) <= k]
        for name, u in (("mean", slab.mean(0)), ("max", slab.max(0))):
            result[name + str(k)] = round(float(np.corrcoef(u[keep], reference[keep])[0, 1]), 5)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("prediction", type=Path)
    args = parser.parse_args()
    cfg = manifest("p358")
    folder = args.prediction / "p358"
    keys = set(map(tuple, cfg["windows_zyx"]))
    tile = read_tiles(folder, keys)
    p, n, g, r, v = reference(cfg, args.cache)
    check_schedule(cfg, p[g])
    offsets = np.arange(-cfg["max_offset"], cfg["max_offset"] + 1, 2, dtype="f")
    field = project(p[g], n[g], offsets, tile, keys)
    higher = p[g][:, 0] >= cfg["reserved_min_z"]
    result = {
        "model": json.loads((folder / "model.json").read_text()),
        "tiles": len(keys),
        "reserved_min_z": cfg["reserved_min_z"],
        "points": int(g.sum()),
        "min_z": float(p[g][:, 0].min()),
        "max_z": float(p[g][:, 0].max()),
        "all": score(field, r[g], offsets, v[g]),
        "highest_third": score(field, r[g], offsets, v[g] & higher),
    }
    preview = np.zeros_like(r)
    preview[g] = field[np.abs(offsets) <= 4].mean(0)
    panel(preview, g).save(folder / "mean4.png")
    panel(r, g & v).save(folder / "reader-v3.png")
    save_depth(folder, field, offsets, g)
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
