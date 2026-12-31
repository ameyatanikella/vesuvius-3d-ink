"""Build a standalone, offline comparison of completed CT fields and public references."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .input import BASE, manifest


def inline(image):
    raw = io.BytesIO()
    image.save(raw, format="PNG")
    return "data:image/png;base64," + base64.b64encode(raw.getvalue()).decode("ascii")


def read_depth(path):
    with np.load(path, allow_pickle=False) as data:
        support = data["support"]
        offsets = data["offsets"]
        scores = data["scores"].astype("f") / 65535
    if scores.shape != (len(offsets), support.sum()) or not support.any():
        raise ValueError(f"Invalid depth stack {path}")
    average = scores[abs(offsets) <= 4].mean(0)
    low, high = np.percentile(average, [15, 99.6])

    def show(values):
        a = np.zeros(support.shape, "u1")
        a[support] = np.clip((values - low) * 255 / max(high - low, 1.0e-6), 0, 255).astype("u1")
        return inline(Image.fromarray(a))

    return {
        "size": list(reversed(support.shape)),
        "offsets": offsets.tolist(),
        "frames": [show(v) for v in scores],
        "mean": show(average),
        "max": show(scores[abs(offsets) <= 4].max(0)),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
    }


def surface(root, name, winding=None):
    folder = root / name
    stats = json.loads((folder / "metrics.json").read_text())
    cfg = manifest(name)
    prefix = winding + "-" if winding else ""
    result = read_depth(folder / (prefix + "depth.npz"))
    version = stats["model"]["model"]
    # For display, all score maps use bright ink on a dark background.
    if winding:
        ref = [("labels", "Ink labels"), ("v8in", "Published v8in")]
        label = "PHerc. 1447 · " + winding
        part = stats[winding]
        report = part["detector"]["mean4"]
        desc = (
            f"Mean slab AUROC {report['auroc']:.3f} and average precision {report['ap']:.3f} "
            f"on {part['vertices']:,} annotated vertices. Published v8in AUROC {part['published_v8in']['auroc']:.3f}. "
            "Gray in the label image indicates unscored regions. Some margins of the prediction have partial coverage."
        )
        source = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces"
        credit = "Youssef Nader · winding labels"
    elif name == "p358":
        ref = [("reader-v3", "Greek Library Team · X5c")]
        label = "PHerc. 358"
        sub = stats["highest_third"]
        desc = (
            f"Mean slab correlation {stats['all']['mean4']:.3f} with the published X5c render. "
            f"Of the measured vertices, {sub['vertices']:,} lie in the highest third, with correlation {sub['mean4']:.3f}. "
            "Only this example includes a reserved portion. It was in view when the face rule and the use "
            "of both networks were chosen. No weight was trained on it."
        )
        source = "https://github.com/l-pommeret/PHerc0358-first-letters/tree/30375c2e46e6e355eb1838dfa915671218f57b49/submissions/04_2026-11-13_X5c"
        credit = "Greek Library Team · Site B"
    else:
        ref = [("reader-v4", "Reader V4"), ("reader-v3", "Reader V3"), ("argus-v3", "Argus V3")]
        label = "PHerc. 211" if name == "p211" else "PHerc. 306 B"
        spatial = stats["relative_abs_10"]
        desc = (
            f"Mean slab correlation {stats['reader-v4']['mean4']:.3f} with Reader V4 on the published mesh. "
            f"At ±10 voxels, the mean absolute contrast between high and low reference regions is {spatial:.1%} "
            "of the contrast at the surface. The detector uses the networks behind the first two references. "
            "Argus V3 was fine-tuned from Reader V3."
        )
        source = "https://scrollprize.org/data_browser/" + cfg["scroll"]
        credit = "Vesuvius Challenge · public surface"
    result.update(
        label=label,
        description=desc,
        source=source,
        credit=credit,
        revision=version,
        tiles=stats["tiles"],
        refs=[],
    )
    for path, title in ref:
        with Image.open(folder / (prefix + path + ".png")) as im:
            if list(im.size) != result["size"]:
                raise ValueError("Reference and depth dimensions differ")
            result["refs"].append({"name": title, "image": inline(im)})
    return result


def build(panels, notes, dest):
    if not panels or len({p["revision"] for p in panels}) != 1:
        raise ValueError("Supply at least one panel from a single model version")
    payload = json.dumps({"panels": panels, "notes": notes}, ensure_ascii=True, allow_nan=False)
    template = (BASE / "review.html").read_text()
    assert template.count("@@DATA@@") == 1
    html = template.replace("@@DATA@@", payload.replace("<", r"\u003c"))
    dest.write_text(html, encoding="utf-8")
    print("Saved", dest, "with", len(panels), "comparisons in", dest.stat().st_size, "bytes")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    panels = []
    root = args.predictions
    for name in ["p211", "p306", "p1447", "p358"]:
        if not (root / name / "metrics.json").exists():
            continue
        if name == "p1447":
            panels.extend(surface(root, name, w) for w in manifest(name)["windings"])
        else:
            panels.append(surface(root, name))
    notes = []
    annotation = root / "p841" / "metrics.json"
    if annotation.exists():
        a = json.loads(annotation.read_text())
        if a["model"]["model"] != panels[0]["revision"]:
            raise ValueError("Incompatible PHerc. 841 run")
        notes.append(
            f"On PHerc. 841, the AUROC averaged over {a['blocks']} blocks is "
            f"{a['point']['mean_block_auc']:.3f}. With all {a['positives'] + a['negatives']:,} "
            f"annotated points pooled it is {a['point']['auc']:.3f}. "
            "The annotations were transferred from a higher resolution scan."
        )
    build(panels, notes, args.destination)


if __name__ == "__main__":
    main()
