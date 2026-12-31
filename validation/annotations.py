"""Independent PHerc. 841 evaluation using public high-resolution ink and supervision masks."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import rankdata

from . import fields
from .input import Tiles, manifest, octants, safe_get


def fetch_annotations(cfg, cache):
    root = cache / "surfaces" / cfg["scroll"] / "segments"
    for group in cfg["assets"]:
        segment = group["segment"]
        for relative, digest in group.items():
            if relative == "segment":
                continue
            dest = root / segment / relative
            if dest.is_file():
                if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                    raise ValueError("Annotation checksum mismatch in " + str(dest))
                continue
            body = safe_get(cfg["root"] + segment + "/" + relative, digest=digest)
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(body)
    return root


def project(folder, ref=None, destination=None):
    """Read a 4-pixel grid in the fine masks and map pixel centers onto the native CT mesh."""
    mesh = next(folder.glob("mesh/*.tifxyz"))
    label = next(folder.glob("ink-labels/2.403*/*"))
    g = np.stack([tifffile.imread(mesh / (axis + ".tif")).astype("d") for axis in "zyx"], -1)
    valid = (g > 0).all(-1)
    h, w = valid.shape
    mask = zarr.open_array(str(label / "supervision.zarr/0"), mode="r")
    a, b = np.nonzero(mask[2::4, 2::4] > 0)
    ink = zarr.open_array(str(label / "inklabels.zarr/0"), mode="r")[2::4, 2::4][a, b] > 0
    y = (a * 4 + 2.5) / mask.shape[0] * h
    x = (b * 4 + 2.5) / mask.shape[1] * w
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    use = (i < h - 1) & (j < w - 1)
    i, j, y, x, ink = [t[use] for t in (i, j, y, x, ink)]
    use = valid[i, j] & valid[i + 1, j] & valid[i, j + 1] & valid[i + 1, j + 1]
    i, j, y, x, ink = [t[use] for t in (i, j, y, x, ink)]
    u, v = (y - i)[:, None], (x - j)[:, None]
    p = (
        (1 - u) * (1 - v) * g[i, j]
        + u * (1 - v) * g[i + 1, j]
        + (1 - u) * v * g[i, j + 1]
        + u * v * g[i + 1, j + 1]
    )
    points = np.rint(p.astype("f")).astype(np.int64)
    if ref is None:
        return points, ink
    mesh_scale = np.array(json.loads((mesh / "meta.json").read_text())["scale"])
    if not np.array_equal(mesh_scale, [0.05, 0.05]):
        raise ValueError("Expected mesh nodes spaced every 20 pixels")
    coords = (np.stack((y, x)) * 20 - 4) / 8
    images = []
    destination.mkdir(exist_ok=True, parents=True)
    for model, item in ref.items():
        path = destination / (model + ".jpg")
        if not path.exists():
            path.write_bytes(safe_get(item["url"], digest=item["sha256"]))
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Reference digest mismatch")
        with Image.open(path) as im:
            image = np.asarray(im.convert("L"), dtype="f")
        images.append(ndi.map_coordinates(image, coords, order=1, mode="nearest") / 255)
    return points, ink, np.stack(images, axis=-1)


def targets(cfg, root, ct, cap=600, reference_path=None):
    """Collapse duplicate voxels by majority vote and sample each class in a fixed order."""
    if reference_path is None:
        src = [project(root / g["segment"]) for g in cfg["assets"]]
        p, y = map(np.concatenate, zip(*src))
    else:
        names = [g["segment"] for g in cfg["assets"]]
        refs = cfg["references"]
        if any(list(refs[n]) != list(refs[names[0]]) for n in names):
            raise ValueError("Inconsistent model order")
        src = [project(root / n, refs[n], reference_path / n) for n in names]
        p, y, images = map(np.concatenate, zip(*src))
    # Encode points in z,y,x order. Native y and x are below 20000.
    u, idx = np.unique((p[:, 0] * 20000 + p[:, 1]) * 20000 + p[:, 2], return_inverse=True)
    y = np.bincount(idx, weights=y) / np.bincount(idx) > 0.5
    if reference_path is not None:
        frequency = np.bincount(idx)
        averages = np.stack([np.bincount(idx, weights=v) / frequency for v in images.T])
    p = np.stack([u // 400000000, u // 20000 % 20000, u % 20000], 1)
    k = p // 128
    code = (k[:, 0] * 1000 + k[:, 1]) * 1000 + k[:, 2]
    order = code.argsort(kind="stable")
    code, p, y = code[order], p[order], y[order]
    out = {}
    for i, k in enumerate(cfg["source_blocks_zyx"]):
        q = (k[0] * 1000 + k[1]) * 1000 + k[2]
        l, r = np.searchsorted(code, [q, q + 1])
        x = p[l:r] - np.array(k) * 128
        good = ct.get(tuple(k))[tuple(x.T)] > 0
        ink = y[l:r][good]
        rng = np.random.default_rng(i)
        j = np.concatenate([rng.permutation(np.flatnonzero(t))[:cap] for t in (ink, ~ink)])
        out[tuple(k)] = (x[good][j], ink[j])
        if reference_path is not None:
            out[tuple(k)] += (averages[:, order[l:r][good][j]],)
    return out


def auc(score, ink):
    positive = ink.sum()
    return float(
        (rankdata(score)[ink].sum() - positive * (positive + 1) / 2)
        / (positive * (len(ink) - positive))
    )


def evaluate(cfg, query, read):
    sums = {k: np.zeros((3, len(v[1])), "f") for k, v in query.items()}
    for key in cfg["windows_zyx"]:
        x = read(tuple(key))
        w = x["weight"].astype("f")
        raw = x["prob"].astype("f") / 255
        # The neighborhood mean is a separate robustness diagnostic for annotation transfer.
        fields = [w * raw, w * ndi.uniform_filter(raw, 5), w]
        for k in octants(key):
            if k not in query:
                continue
            p = query[k][0]
            idx = (p + (np.array(k) - key) * 128 - 24.5) * 0.5
            for row, v in zip(sums[k], fields):
                row += ndi.map_coordinates(v, idx.T, order=1, mode="constant")
    data = []
    for k, x in sums.items():
        w = x[-1]
        keep = w > 0.025
        ink = query[k][1][keep]
        if min(ink.sum(), (~ink).sum()) < 20:
            continue
        v = x[:-1, keep] / w[keep]
        if len(query[k]) == 3:
            v = np.concatenate((v, query[k][2][:, keep]))
        data.append((k, v, ink))
    return data


def summarize(data, references=()):
    labels = np.concatenate([item[2] for item in data])
    result = {
        "positives": int(labels.sum()),
        "negatives": int((~labels).sum()),
        "blocks": len(data),
    }
    for i, name in enumerate(["point", "neighborhood_mean", *references]):
        s = np.concatenate([item[1][i] for item in data])
        clustered = defaultdict(list)
        for k, x, y in data:
            clustered[k[0]].append(auc(x[i], y))
        groups = np.array([[sum(a), len(a)] for a in clustered.values()])
        if i == 0:
            primary = groups
        rng = np.random.default_rng(558)
        samples = rng.integers(len(groups), size=(5000, len(groups)))
        draws = groups[samples].sum(1)
        ci = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
        result[name] = {
            "auc": round(auc(s, labels), 5),
            "mean_block_auc": round(float(groups[:, 0].sum() / len(data)), 5),
            "mean_block_auc_z_bootstrap": np.round(ci, 5).tolist(),
            "mean_positive": round(float(s[labels].mean()), 5),
            "mean_negative": round(float(s[~labels].mean()), 5),
        }
        if i >= 2:
            diff = primary[samples].sum(1)[:, 0] - draws[:, 0]
            result[name]["point_minus_reference_mean_block_auc_z_bootstrap"] = (
                np.percentile(diff / draws[:, 1], [2.5, 97.5]).round(5).tolist()
            )
    result["z_groups"] = len(groups)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument(
        "--compare-images",
        action="store_true",
        help="Sample the public surface JPEGs on the same points",
    )
    args = parser.parse_args()
    cfg = manifest("p841")
    root = fetch_annotations(cfg, args.cache)
    folder = args.cache / "references" / cfg["scroll"] if args.compare_images else None
    query = targets(cfg, root, Tiles(args.cache / cfg["scroll"]), reference_path=folder)
    out = args.prediction / "p841"

    def read(k):
        return fields.read(out, k)

    data = evaluate(cfg, query, read)
    names = tuple(next(iter(cfg["references"].values()))) if args.compare_images else ()
    stats = summarize(data, names)
    stats["windows"] = len(cfg["windows_zyx"])
    stats["model"] = json.loads((out / "model.json").read_text())
    (out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
