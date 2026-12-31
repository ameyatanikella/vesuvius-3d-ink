"""Score PHerc. 1447 using Youssef Nader's public winding annotations after prediction."""

import argparse
import hashlib
import json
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
from .annotations import auc
from .input import manifest, safe_get
from .render import panel, save_depth


def assets(cfg, cache):
    root = cache / "annotations_1447"
    for key, sha in cfg["assets"].items():
        f = root / key
        if f.is_file():
            if hashlib.sha256(f.read_bytes()).hexdigest() != sha:
                raise ValueError("Annotation hash mismatch at " + key)
        else:
            data = safe_get(cfg["root"] + key, digest=sha)
            f.parent.mkdir(exist_ok=True, parents=True)
            f.write_bytes(data)
    return root


def load(root, cfg, name):
    folder = root / name
    meta = json.loads((folder / "tifxyz/meta.json").read_text())
    if meta["scale"] != [0.25, 0.25] or not cfg["volume"].endswith(meta["volume"]):
        raise ValueError("Incompatible mesh and CT scan")
    p = np.stack([tifffile.imread(folder / "tifxyz" / (c + ".tif")) for c in "zyx"], -1).astype("f")
    n = np.cross(*np.gradient(p, axis=(0, 1)))
    length = np.linalg.norm(n, axis=-1)
    n /= np.maximum(length, 1e-6)[..., None]
    valid = (p > 0).all(-1) & (length > 1) & (length < 64)

    def vertices(path):
        with Image.open(folder / path) as im:
            result = np.asarray(im.convert("L"))[::4, ::4].copy()
        if result.shape != valid.shape:
            raise ValueError("Expected a render at exactly 4x the mesh dimensions")
        return result

    trust = (vertices("labels/mask.png") > 0) & valid
    ink = vertices("labels/inklabels.png") > 127
    reference = vertices("predictions/v8in.png").astype("f") / 255
    if trust.sum() != cfg["trusted_counts"][name]:
        raise ValueError("The number of annotated vertices changed")
    # Include the surrounding rectangle for the display. The mask never changes the score values.
    rows, cols = np.nonzero(trust)
    box = tuple(slice(max(0, x.min() - 20), x.max() + 21) for x in (rows, cols))
    return tuple(x[box].copy() for x in (p, n, valid, trust, ink, reference))


def average_precision(score, y):
    """Noninterpolated PR area. Include all tied scores at the same threshold."""
    order = np.argsort(score, kind="stable")[::-1]
    end = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[end]
    return float(np.sum(np.diff(np.r_[0, tp]) * (tp / (end + 1))) / tp[-1])


def summarize(score, y):
    if not y.any() or y.all() or not np.isfinite(score).all():
        raise ValueError("Metrics require both classes and finite predictions")
    return {"auroc": round(auc(score, y), 5), "ap": round(average_precision(score, y), 5)}


def check_schedule(cfg, vertices):
    """Verify all centers within support + interpolation + normal offsets are present."""
    r = 103 + 2 + cfg["max_offset"]
    lo = np.ceil((vertices.min(0) - r - 127.5) / 128).astype(int)
    hi = np.floor((vertices.max(0) + r - 127.5) / 128).astype(int)
    candidates = list(product(*(range(a, b + 1) for a, b in zip(lo, hi))))
    distances = cKDTree(vertices).query(np.asarray(candidates) * 128 + 127.5, p=np.inf)[0]
    keys = set(map(tuple, cfg["windows_zyx"]))
    if any(k not in keys and d <= r for k, d in zip(candidates, distances)):
        raise ValueError("The schedule omits a contributing crop")


def read_tiles(folder, keys):
    for k in keys:
        if not fields.ready(folder, k):
            raise FileNotFoundError("Prediction incomplete for " + str(k))

    @lru_cache(64)
    def tile(k):
        if k not in keys:
            return None
        return fields.read(folder, k)

    return tile


def sample_grid(coords, block):
    """Trilinear interpolation on a stride-two lattice in 64³ chunks, including corner cases."""
    if np.any(coords < 0):
        raise ValueError("Expected interior samples")
    keys = np.floor(coords / 64).astype(np.int32)
    codes = (keys[:, 0] * 1000 + keys[:, 1]) * 1000 + keys[:, 2]
    order = np.argsort(codes, kind="stable")
    result = np.empty(len(coords), dtype="f")
    # A single extra lattice row on each side of a chunk covers interpolation at the far edge.
    box = np.empty((65,) * 3, "u1")
    pieces = list(product((0, 1), repeat=3))
    for j in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1):
        if not len(j):
            continue
        k = keys[j[0]]
        local = coords[j] - 64 * k
        edge = (local > 63).any(axis=0)
        for delta in pieces:
            if any(x and not e for x, e in zip(delta, edge)):
                continue
            src = tuple(slice(0, 1) if x else slice(None) for x in delta)
            dest = tuple(slice(64, 65) if x else slice(0, 64) for x in delta)
            box[dest] = block(tuple(k + delta))[src]
        result[j] = nd.map_coordinates(box, local.T, order=1, mode="constant", output=np.float32)
    return result / 255


def project(p, n, offsets, tile, keys):
    # This lattice is translated by 64 native voxels from the default volume runner.
    # Thus key k has a crop origin of 128*k and an output-core origin of 128*k+64.
    shape = tuple((np.max(list(keys), axis=0) + 2) * 128)

    @lru_cache(96)
    def block(k):
        return blend(k, shape, 2, tile)

    field = np.empty((len(offsets), len(p)), dtype="f")
    # Process thin strips in z order to bound the working set.
    order = np.argsort(p[:, 0], kind="stable")
    for j in np.array_split(order, max(1, len(order) // 40000)):
        q = p[j][None] + n[j][None] * offsets[:, None, None]
        lattice = ((q - 64.5) * 0.5).reshape(-1, 3)
        field[:, j] = sample_grid(lattice, block).reshape(len(offsets), -1)
    block.cache_clear()
    return field


def match_sheets(p, n, q, m):
    """Pair nearby annotated vertices across windings without consulting ink labels."""
    # A reciprocal nearest match prevents many-to-one pairs at mask boundaries.
    d, j = cKDTree(q).query(p, distance_upper_bound=64)
    _, nearest = cKDTree(p).query(q, distance_upper_bound=64)
    use = np.flatnonzero(np.isfinite(d) & (d >= 5))
    i = use[nearest[j[use]] == use]
    other, gap = j[i], d[i]
    ray = (q[other] - p[i]) / gap[:, None]
    # The line connecting the points must follow both normals. Ignore sign.
    valid = np.abs((n[i] * ray).sum(-1)) >= 0.9
    valid &= np.abs((m[other] * ray).sum(-1)) >= 0.9
    valid &= np.abs((n[i] * m[other]).sum(-1)) >= 0.85
    return i[valid], other[valid], gap[valid]


def paired_scores(sa, sb, ya, yb):
    """Report the ordering on unlike labels and the background on like labels."""
    different = ya != yb
    result = {"pairs": len(ya), "one_inked": int(different.sum())}
    if different.any():
        pos = np.where(ya, sa, sb)[different].astype("d")
        neg = np.where(ya, sb, sa)[different].astype("d")
        correct = (pos > neg) + 0.5 * (pos == neg)
        first = ya[different]
        result.update(
            correct_sheet=round(float(correct.mean()), 5),
            mean_inked=round(float(pos.mean()), 5),
            mean_blank_next_to_ink=round(float(neg.mean()), 5),
            mean_difference=round(float((pos - neg).mean()), 5),
        )
        # A preferred winding can win a raw majority when positives are unbalanced.
        # Condition on each ink location, then give the two directions equal weight.
        directions = []
        for side, selection in [("first", first), ("second", ~first)]:
            result[side + "_only_inked"] = int(selection.sum())
            if selection.any():
                value = float(correct[selection].mean())
                directions.append(value)
                result[side + "_only_correct"] = round(value, 5)
        if len(directions) == 2:
            result["balanced_correct_sheet"] = round(float(np.mean(directions)), 5)
    for label, choose in [("both_blank", ~ya & ~yb), ("both_inked", ya & yb)]:
        result[label] = int(choose.sum())
        if choose.any():
            result["mean_" + label] = round(float((sa[choose] + sb[choose]).mean() / 2), 5)
    return result


def paired_uncertainty(midpoint, ya, yb, scores):
    """Resample 128-voxel spatial blocks, with identical draws for every score map."""
    idx = np.flatnonzero(ya != yb)
    if not len(idx) or len(np.unique(ya[idx])) != 2:
        return {}
    _, group = np.unique(np.floor(midpoint[idx] / 128), axis=0, return_inverse=True)
    count = int(group.max()) + 1
    rng = np.random.default_rng(176)
    sel = rng.integers(count, size=(5000, count))
    first = ya[idx]
    den = np.array([np.bincount(group, weights=u, minlength=count) for u in [first, ~first]])
    totals = den[:, sel].sum(-1)
    ok = (totals > 0).all(0)
    samples = {}
    for key, (a, b) in scores.items():
        a, b = a[idx], b[idx]
        correct = np.where(first, a > b, b > a) + 0.5 * (a == b)
        num = np.array(
            [np.bincount(group, weights=correct * u, minlength=count) for u in [first, ~first]]
        )
        samples[key] = (num[:, sel[ok]].sum(-1) / totals[:, ok]).mean(0)

    def limits(x):
        return np.percentile(x, [2.5, 97.5]).round(5).tolist()

    report = {
        "groups": count,
        "draws_with_both_directions": int(ok.sum()),
        "balanced_correct_sheet": {k: limits(s) for k, s in samples.items()},
    }
    if "published_v8in" in samples and "mean4" in samples:
        report["mean4_minus_published_v8in"] = limits(samples["mean4"] - samples["published_v8in"])
    return report


def adjacent(a, b):
    """A head-to-head localization check with a surface-based comparator."""
    p, n, y, first = a
    q, m, z, second = b
    i, j, gap = match_sheets(p, n, q, m)
    if not len(gap):
        raise ValueError("No matches on adjacent windings")
    result = {
        "distance_percentiles_10_50_90": np.round(np.percentile(gap, [10, 50, 90]), 3).tolist()
    }
    for name, take in [
        ("all", np.ones(len(gap), bool)),
        ("under_24_voxels", gap < 24),
        ("24_voxels_or_more", gap >= 24),
    ]:
        one, two = i[take], j[take]
        result[name] = {
            key: paired_scores(first[key][one], second[key][two], y[one], z[two]) for key in first
        }
        result[name]["block_bootstrap"] = paired_uncertainty(
            0.5 * (p[one] + q[two]),
            y[one],
            z[two],
            {key: (first[key][one], second[key][two]) for key in first},
        )
    return result


def evaluate(folder, cfg, name, root, tile):
    p, n, valid, trust, ink, reference = load(root, cfg, name)
    check_schedule(cfg, p[trust])
    keys = set(map(tuple, cfg["windows_zyx"]))
    centers = np.array(sorted(keys), dtype="f") * 128 + 127.5
    display = valid.copy()
    display[valid] = cKDTree(centers).query(p[valid], p=np.inf)[0] <= 64.0001
    if np.any(trust & ~display):
        raise ValueError("Incomplete coverage at trusted vertices")
    offsets = np.arange(-cfg["max_offset"], cfg["max_offset"] + 1, 2, dtype="f")
    field = project(p[display], n[display], offsets, tile, keys)
    select = trust[display]
    y = ink[trust]
    stats = {
        "vertices": int(trust.sum()),
        "positive": int(y.sum()),
        "prevalence": round(float(y.mean()), 5),
        "published_v8in": summarize(reference[trust], y),
        "detector": {},
    }
    for k in range(0, cfg["max_offset"] + 1, 2):
        a = field[np.abs(offsets) <= k]
        for op, x in [("mean", a.mean(0)), ("max", a.max(0))]:
            stats["detector"][op + str(k)] = summarize(x[select], y)
    preview = np.zeros(valid.shape, dtype="f")
    preview[display] = field[np.abs(offsets) <= 4].mean(0)
    panel(preview, display).save(folder / (name + "-mean4.png"))
    panel(reference, display).save(folder / (name + "-v8in.png"))
    Image.fromarray(np.where(trust, ink.astype("u1") * 255, 64).astype("u1")).save(
        folder / (name + "-labels.png")
    )
    save_depth(folder, field, offsets, display, name + "-")
    contrast = field[:, select][:, y].mean(1) - field[:, select][:, ~y].mean(1)
    stats["depth_contrast"] = {str(int(d)): round(float(v), 5) for d, v in zip(offsets, contrast)}
    pairs = (
        p[trust],
        n[trust],
        y,
        {
            "published_v8in": reference[trust],
            "center": field[offsets == 0][0, select],
            "mean4": field[np.abs(offsets) <= 4].mean(0)[select],
            "max4": field[np.abs(offsets) <= 4].max(0)[select],
        },
    )
    return stats, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("prediction", type=Path)
    args = parser.parse_args()
    cfg = manifest("p1447")
    folder = args.prediction / "p1447"
    keys = set(map(tuple, cfg["windows_zyx"]))
    tile = read_tiles(folder, keys)
    root = assets(cfg, args.cache)
    result = {"model": json.loads((folder / "model.json").read_text()), "tiles": len(keys)}
    samples = []
    for name in cfg["windings"]:
        stats, sample = evaluate(folder, cfg, name, root, tile)
        samples.append(sample)
        result[name] = stats
        print(name, stats, flush=True)
    result["adjacent"] = adjacent(*samples)
    print("Near-sheet ordering", result["adjacent"]["under_24_voxels"]["mean4"])
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
