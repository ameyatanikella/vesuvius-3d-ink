"""Audit responses to published Reader V3 marks, including known false alarms."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as nd

from . import fields
from .annotations import auc
from .input import BASE, safe_get


def dataset():
    return json.loads((BASE / "challenge-marks.json").read_text())


def download(cfg, cache):
    archive = cache / "hard-negatives-v1.tar"
    if not archive.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = archive.with_suffix(".part")
        tmp.write_bytes(safe_get(cfg["url"], size=cfg["size"], digest=cfg["digest"]))
        tmp.replace(archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != cfg["digest"]:
            raise ValueError("Unrecognized mark dataset")
    return archive


def assets(archive, name, meta):
    """Read only the listed local images from the verified archive."""
    result = {}
    for key, digest in meta["sha256"].items():
        item = archive.getmember("hard-negatives-v1/" + name + "/" + key)
        if not item.isfile() or not 0 < item.size < 5_000_000:
            raise ValueError("Invalid case member")
        raw = archive.extractfile(item).read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Incorrect hash for " + name + "/" + key)
        if key.endswith(".tif"):
            result[key] = tifffile.imread(io.BytesIO(raw))
    return result


def region(meta, images):
    """Map every other render pixel to its 3D position after prediction."""
    y, x, h, w = meta["crop_yxhw"]
    mark = images["mark.tif"] > 0
    reader = images["v3_" + meta["side"] + ".tif"].astype("f") / 255
    if mark.shape != (h, w) or reader.shape != (h, w):
        raise ValueError("Incompatible mark files")
    nodes = np.stack([images["surface.tifxyz/" + c + ".tif"] for c in "zyx"], 0).astype("f")
    # Coordinate convention in the source datasheet is render pixel = node index x 20.
    rc = np.mgrid[y : y + h : 2, x : x + w : 2].astype("f") / 20
    rc -= np.asarray(meta["node_rc"], "f")[:, None, None]
    valid = (nodes > 0).all(0)
    ok = nd.map_coordinates(valid.astype("f"), rc, order=1, mode="constant") > 0.999
    p = np.stack([nd.map_coordinates(x, rc, order=1, mode="constant") for x in nodes], -1)
    n = np.cross(*np.gradient(p, axis=(0, 1)))
    length = np.linalg.norm(n, axis=-1)
    n /= np.maximum(length, 1.0e-6)[..., None]
    q = p - np.array(meta["key"], "f") * 128
    # Entire projected slab must be in the crop's output support, including interpolation.
    ok = nd.minimum_filter(ok, size=3) & (length > 0.5) & (length < 24)
    ok &= (np.abs(q - 127.5) <= 98.5).all(-1)
    return q[ok], n[ok], mark[::2, ::2][ok], reader[::2, ::2][ok]


def sample(ink, q, n):
    result = []
    for d in [-4, -2, 0, 2, 4]:
        ij = (q + d * n - 24.5) * 0.5
        result.append(nd.map_coordinates(ink, ij.T, order=1, mode="constant", output=np.float32))
    return np.mean(result, axis=0) / 255


def one(score, mark):
    """Record both a case-level score and a within-case contrast diagnostic."""
    p90 = float(np.percentile(score[mark], 90)) if mark.any() else None
    mark_auc = auc(score, mark) if mark.any() and not mark.all() else None
    return {"p90": p90, "mark_auc": mark_auc}


def compare(rows, model, metric):
    use = [r for r in rows if r[model][metric] is not None]
    y = np.asarray([r["kind"] == "positive" for r in use], bool)
    score = np.asarray([r[model][metric] for r in use])
    result = {"n": len(rows), "unscored": len(rows) - len(use)}
    if y.any() and not y.all():
        result["case_auc"] = round(auc(score, y), 5)
    for kind, j in [("positive", y), ("negative", ~y)]:
        if not j.any():
            continue
        values = score[j]
        result[kind] = {"count": int(j.sum()), "median": round(float(np.median(values)), 5)}
        if metric == "mark_auc":
            result[kind]["response_ge_0.7"] = int((values >= 0.7).sum())
    return result


def analyze(cfg, cache, results):
    folder = results / "hard"
    rows = []
    models = set()
    with tarfile.open(download(cfg, cache), mode="r:") as archive:
        for name, meta in cfg["marks"].items():
            root = folder / meta["scroll"]
            job = json.loads((root / "model.json").read_text())
            models.add(
                (job["model"], job["weights"], job["batch"], job["device"], job["depth_order"])
            )
            ink = fields.read(root, meta["key"])["prob"]
            q, n, mark, ref = region(meta, assets(archive, name, meta))
            predicted = sample(ink, q, n)
            rows.append(
                {
                    "id": name,
                    "split": meta["split"],
                    "kind": meta["kind"],
                    "cause": meta["cause"],
                    "inside": int(mark.sum()),
                    "outside": int((~mark).sum()),
                    "detector": one(predicted, mark),
                    "published_v3": one(ref, mark),
                }
            )
    if len(models) != 1:
        raise ValueError("Different models were used")
    summaries = {}
    groups = {
        "all": rows,
        "dev": [r for r in rows if r["split"] == "dev"],
        "test": [r for r in rows if r["split"] == "test"],
    }
    for c in sorted({r["cause"] for r in rows if r["kind"] == "negative"}):
        groups[c] = [r for r in rows if r["kind"] == "negative" and r["cause"] == c]
    for name, group in groups.items():
        summaries[name] = {
            m: {t: compare(group, m, t) for t in ["p90", "mark_auc"]}
            for m in ["detector", "published_v3"]
        }
    return {"model": next(iter(models)), "summary": summaries, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("prediction", type=Path)
    a = parser.parse_args()
    report = analyze(dataset(), a.cache, a.prediction)
    path = a.prediction / "hard" / "metrics.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"]["all"], indent=2))


if __name__ == "__main__":
    main()
