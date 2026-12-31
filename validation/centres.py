"""Relearn the two tables of the centre estimator, and test it on scrolls it has not seen.

The seven official umbilicus files are the reference. Tables use only votes below two
thirds of the scan height, so nothing from a reserved region enters them. The held-out
test leaves out one whole scroll at a time.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from ink import umbilicus as estimator
from ink.center import Umbilicus

BASE = Path(__file__).resolve().parents[1]
VOLUMES = json.loads((BASE / "docs" / "volumes.json").read_text())
VOTES = Path(__file__).with_name("centre-votes.npz")
COLUMNS = ["z", "y", "x", "normal_y", "normal_x", "strength"]


def official():
    """Scrolls whose bundled file was not produced by the estimator."""
    result = {}
    for path in sorted((BASE / "umbilicus").glob("*.json")):
        if not json.loads(path.read_text()).get("metadata", {}).get("estimated"):
            result[path.stem] = Umbilicus.read(path)
    return result


def cosines(votes, centre):
    """Cosine between each vote and the direction to the centre, and the distance."""
    offset = np.stack([centre.at(z) for z in votes[:, 0]]) - votes[:, 1:3]
    distance = np.linalg.norm(offset, axis=1)
    return (offset * votes[:, 3:5]).sum(1) / np.maximum(distance, 1), distance


def outside(scroll, votes):
    """Votes whose whole crop lies below the reserved third."""
    return votes[:, 0] < VOLUMES[scroll]["shape_zyx"][0] * 2 / 3 - 128


def learn(votes, centres):
    """Return the ALIGNMENT and TRUST tables and the number of votes behind them."""
    cosine, strength = [], []
    for scroll in centres:
        c, distance = cosines(votes[scroll], centres[scroll])
        use = outside(scroll, votes[scroll]) & (distance > 500)
        cosine.append(c[use])
        strength.append(votes[scroll][use, 5])
    cosine, strength = np.concatenate(cosine), np.concatenate(strength)
    count = np.histogram(np.abs(cosine), np.linspace(0, 1, 11))[0] + 5.0
    group = np.digitize(strength, estimator.STRENGTH) - 1
    trust = [
        ((cosine[group == i] > 0).sum() + 4) / ((group == i).sum() + 6)
        for i in range(len(estimator.STRENGTH) - 1)
    ]
    return count / count.sum() * 10, np.clip(trust, 0.5, 0.98), len(cosine)


def held_out(scroll, votes, centres):
    """Fit one scroll with tables from the others and compare with its official file."""
    alignment, trust, _ = learn(votes, {k: v for k, v in centres.items() if k != scroll})
    saved = estimator.ALIGNMENT, estimator.TRUST
    estimator.ALIGNMENT, estimator.TRUST = alignment, trust
    try:
        points = estimator.solve(votes[scroll], VOLUMES[scroll]["shape_zyx"][1:])
    finally:
        estimator.ALIGNMENT, estimator.TRUST = saved
    fitted, _ = cosines(votes[scroll], Umbilicus(points))
    truth, _ = cosines(votes[scroll], centres[scroll])
    wrong = np.sign(fitted) != np.sign(truth)
    top = votes[scroll][:, 0] >= VOLUMES[scroll]["shape_zyx"][0] * 2 / 3
    return {
        "votes": len(wrong),
        "fibers_disagree": round(float((truth < 0).mean()), 4),
        "wrong_side": round(float(wrong.mean()), 4),
        "wrong_side_top_third": round(float(wrong[top].mean()), 4),
    }


def collect(scrolls, workers):
    votes = {}
    with ProcessPoolExecutor(workers) as pool:
        for scroll in scrolls:
            url = VOLUMES[scroll]["url"]
            mask = np.asarray(estimator.level(url, 5)[:]) > 0
            keys = estimator.plan(mask, 14, 56)
            found = pool.map(partial(estimator.vote, url), keys, chunksize=4)
            votes[scroll] = np.array([v for v in found if v])
            print(scroll, len(votes[scroll]), "votes", flush=True)
    return votes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path, help="Sample the public scans again into this .npz")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    centres = official()
    if args.collect:
        votes = collect(centres, args.workers)
        np.savez_compressed(args.collect, columns=COLUMNS, **votes)
    else:
        with np.load(VOTES) as data:
            votes = {s: data[s] for s in centres}
    alignment, trust, count = learn(votes, centres)
    rows = {s: held_out(s, votes, centres) for s in centres}
    names = ["fibers_disagree", "wrong_side", "wrong_side_top_third"]
    report = {
        "votes_used": count,
        "alignment": np.round(alignment, 3).tolist(),
        "trust": np.round(trust, 3).tolist(),
        "held_out": rows,
        "mean": {n: round(float(np.mean([r[n] for r in rows.values()])), 4) for n in names},
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
