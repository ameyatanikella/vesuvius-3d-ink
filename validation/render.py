"""Measure completed CT predictions using public surface coordinates. No neural calls."""

import argparse
import hashlib
import json
import time
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from ink.stream import blend

from . import fields
from .input import filename, manifest, safe_get

MODELS = ["reader-v4", "reader-v3", "argus-v3"]
OFFSETS = np.arange(-12, 13, 2, dtype="f")
STEP = 2


def load_images(cfg, cache):
    directory = cache / "references" / cfg["scroll"]
    directory.mkdir(parents=True, exist_ok=True)
    for name, info in cfg["references"].items():
        p = directory / name
        if not p.is_file():
            p.write_bytes(safe_get(info["url"], digest=info["sha256"]))
        elif hashlib.sha256(p.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError("Reference checksum failed for " + name)
    y, x, h, w = cfg["window_yxhw"]
    mesh = np.stack([tifffile.imread(directory / (axis + ".tif")) for axis in "zyx"], -1)
    scale = json.loads((directory / "meta.json").read_text())["scale"][0]
    good = (mesh > 0).all(-1)
    nearest = nd.distance_transform_edt(~good, return_indices=True, return_distances=False)
    mesh[~good] = mesh[tuple(nearest[:, ~good])]
    u = np.indices((h, w), dtype="f") + np.array([y, x], dtype="f")[:, None, None]
    xy = (u + 0.5) * scale
    mask = nd.map_coordinates(good.astype("f"), xy, order=1, mode="constant") > 0.999
    p = np.stack(
        [nd.map_coordinates(c, xy, order=3, mode="nearest") for c in np.moveaxis(mesh, -1, 0)], -1
    )
    normal = np.cross(*np.gradient(p, axis=(0, 1)))
    size = np.linalg.norm(normal, axis=-1)
    normal /= np.maximum(0.01, size[..., None])
    mask &= (size > 0.15) & (size < 4.0)
    ref = {}
    for name in MODELS:
        im = np.asarray(Image.open(directory / (name + ".jpg")).convert("L"), dtype="f")
        ref[name] = nd.map_coordinates(im, (u - 3.5) / 8, order=1, mode="nearest")[
            ::STEP, ::STEP
        ].copy()
    return p[::STEP, ::STEP].copy(), normal[::STEP, ::STEP].copy(), mask[::STEP, ::STEP].copy(), ref


def check_coverage(keys, points):
    # A score can depend on an output sample within two native voxels per axis.
    # Tile support = 103 per axis from its center. Max tested normal displacement = 12.
    radius = 103 + 2 + float(abs(OFFSETS).max())
    lo = np.ceil((points.min(0) - radius - 63.5) / 128).astype(int)
    hi = np.floor((points.max(0) + radius - 63.5) / 128).astype(int)
    candidates = list(product(*(range(a, b + 1) for a, b in zip(lo, hi))))
    dist = cKDTree(points).query(np.asarray(candidates) * 128 + 63.5, p=np.inf)[0]
    missing = [k for k, d in zip(candidates, dist) if d <= radius and k not in keys]
    if missing:
        raise ValueError(f"Missing {len(missing)} required crops")


def export_field(cfg, folder, p, normal, mask):
    """Perform the same integer-grid blend as the volume runner before reading any samples."""
    keys = set(map(tuple, cfg["keys_zyx"]))
    check_coverage(keys, p[mask])
    for k in keys:
        if not fields.ready(folder, k):
            raise FileNotFoundError("Prediction incomplete for " + str(k))

    @lru_cache(48)
    def tile(k):
        if k not in keys:
            return None
        return fields.read(folder, k)

    # Only the requested surface samples are interpreted. Unused bounding-box corners
    # may have no predictions. Every contributing overlap at the samples is required.
    extent = int(abs(OFFSETS).max()) + 3
    lo = np.floor((p[mask].min(0) - extent) / 128).astype(int)
    hi = np.ceil((p[mask].max(0) + extent) / 128).astype(int)
    data = np.empty(tuple((hi - lo) * 64), np.uint8)
    for k in product(*(range(a, b) for a, b in zip(lo, hi))):
        offset = (np.asarray(k) - lo) * 64
        data[tuple(map(slice, offset, offset + 64))] = blend(k, tuple(128 * (hi + 2)), 2, tile)
    tile.cache_clear()
    origin = lo.astype("f") * 128 + 0.5
    field = np.zeros((len(OFFSETS),) + mask.shape, "f")
    for i, d in enumerate(OFFSETS):
        ij = (p[mask] + normal[mask] * d - origin) * 0.5
        field[i, mask] = (
            nd.map_coordinates(data, ij.T, order=1, mode="constant", output=np.float32) / 255
        )
    return field


def correlation(a, b, m):
    good = nd.minimum_filter(m, 5)
    x = nd.gaussian_filter(a * m, 3.0 / STEP) / np.maximum(
        1.0e-6, nd.gaussian_filter(m.astype("f"), 3.0 / STEP)
    )
    return round(float(np.corrcoef(x[good], b[good])[0, 1]), 5)


def diagnostics(field, mask, ref):
    values = {}
    for name, y in ref.items():
        m = mask & (y > 2)
        values[name] = {"pixels": int(nd.minimum_filter(m, 5).sum())}
        for k in [0, 2, 4, 6]:
            crop = field[np.abs(OFFSETS) <= k]
            values[name]["mean" + str(k)] = correlation(crop.mean(0), y, m)
            values[name]["max" + str(k)] = correlation(crop.max(0), y, m)
    ref = ref[MODELS[0]]
    good = mask & (ref > 2)
    pos = good & (ref > np.percentile(ref[good], 90))
    neg = good & (ref < np.percentile(ref[good], 50))
    gap = field[:, pos].mean(1) - field[:, neg].mean(1)
    values["depth_contrast"] = {str(int(d)): round(float(v), 5) for d, v in zip(OFFSETS, gap)}
    values["relative_abs_10"] = round(
        float(np.abs(gap[np.abs(OFFSETS) == 10]).mean() / gap[OFFSETS == 0].item()), 5
    )
    return values


def panel(x, m):
    a, b = np.percentile(x[m], [15, 99.6])
    return Image.fromarray(
        np.where(m, (x - a) * 255.0 / max(1.0e-6, b - a), 0.0).clip(0, 255).astype("u1")
    )


def save_depth(folder, field, offsets, support, prefix=""):
    """Store the projected field for repeatable display at fixed contrast, after scoring."""
    values = field if field.ndim == 2 else field[:, support]
    if values.shape != (len(offsets), support.sum()):
        raise ValueError("The sampling grid and support must agree")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1.00001:
        raise ValueError("Expected normalized scores")
    if not np.array_equal(offsets, np.arange(-offsets[-1], offsets[-1] + 1, 2)):
        raise ValueError("Expected offsets in steps of two around the surface")
    # The displays use 16-bit scores. All metrics use the original float32 samples.
    np.savez_compressed(
        folder / (prefix + "depth.npz"),
        support=support.astype(bool),
        offsets=offsets.astype("i2"),
        scores=np.rint(values.clip(0, 1) * 65535).astype("u2"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["p211", "p306"])
    parser.add_argument("cache", type=Path)
    parser.add_argument("prediction", type=Path)
    args = parser.parse_args()
    cfg = manifest(args.panel)
    start = time.perf_counter()
    folder = args.prediction / args.panel
    p, n, g, ref = load_images(cfg, args.cache)
    print("Reading complete predictions for", args.panel, flush=True)
    field = export_field(cfg, folder, p, n, g)
    metrics = diagnostics(field, g, ref)
    stats = [json.loads((folder / (filename(k) + ".json")).read_text()) for k in cfg["keys_zyx"]]
    metrics["tiles"] = len(stats)
    metrics["runtime_s"] = round(sum(s["time_s"] for s in stats), 2)
    metrics["model"] = json.loads((folder / "model.json").read_text())
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    # Use geometry alone for the displayed support, even where a reference is dark.
    m = g
    for key, x in ref.items():
        panel(x, m).save(folder / (key + ".png"))
    panel(field[np.abs(OFFSETS) <= 4].mean(0), m).save(folder / "mean4.png")
    panel(field[np.abs(OFFSETS) <= 4].max(0), m).save(folder / "max4.png")
    panel(field[OFFSETS == 0][0], m).save(folder / "center.png")
    save_depth(folder, field, OFFSETS, m)
    print(metrics, flush=True)
    print("Scored in", round(time.perf_counter() - start, 1), "s")


if __name__ == "__main__":
    main()
