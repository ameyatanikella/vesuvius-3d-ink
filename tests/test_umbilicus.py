"""Tests of the scroll-centre estimator."""

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from ink import umbilicus as estimator
from ink.center import Umbilicus
from validation import centres

BASE = Path(__file__).resolve().parents[1]


def test_solve_finds_a_drifting_centre_despite_wrong_votes():
    rng = np.random.default_rng(0)
    votes = []
    for z in np.linspace(500, 15000, 12):
        centre = np.array([3000 + z * 0.06, 4200 - z * 0.04])
        angle = rng.uniform(0, 2 * np.pi, 50)
        radius = rng.uniform(300, 2600, 50)
        place = centre + radius[:, None] * np.stack([np.sin(angle), np.cos(angle)], 1)
        tilt = rng.normal(0, 0.3, 50)
        inward = centre - place
        inward /= np.linalg.norm(inward, axis=1, keepdims=True)
        c, s = np.cos(tilt)[:, None], np.sin(tilt)[:, None]
        normal = c * inward + s * inward[:, ::-1] * [1, -1]
        normal[rng.random(50) < 0.15] *= -1
        votes.append(np.column_stack([np.full(50, z), place, normal, np.full(50, 0.02)]))
    votes = np.concatenate(votes)
    points = estimator.solve(votes, (7000, 7000))
    truth = np.stack([3000 + points[:, 0] * 0.06, 4200 - points[:, 0] * 0.04], 1)
    assert np.linalg.norm(points[:, 1:] - truth, axis=1).max() < 260
    assert 0.8 < estimator.agreement(votes, points) < 0.9


def test_plan_skips_thin_layers():
    mask = np.zeros((80, 64, 64), bool)
    mask[16:64] = True
    mask[72:, :16, :16] = True
    keys = estimator.plan(mask, 14, 5)
    assert {k[0] for k in keys} == {3, 4, 5, 6}
    assert keys == estimator.plan(mask, 14, 5)
    with pytest.raises(ValueError):
        estimator.plan(np.zeros((80, 64, 64), bool), 14, 5)


def test_vote_points_to_the_written_side(tmp_path):
    from test_model import papyrus

    group = zarr.open_group(tmp_path / "scan.zarr", mode="w", zarr_format=2)
    for written in (1, -1):
        cube = papyrus(np.radians(20), written).reshape(128, 2, 128, 2, 128, 2)
        data = np.rint(cube.mean((1, 3, 5))).astype("u1")
        level = group.create_array(
            "1", shape=(256, 256, 256), chunks=(128, 128, 128), dtype="u1", overwrite=True
        )
        level[128:, 128:, :128] = data
        estimator.level.cache_clear()
        row = estimator.vote(str(tmp_path / "scan.zarr"), (1, 1, 0))
        np.testing.assert_allclose(row[:3], [383.5, 383.5, 127.5])
        np.testing.assert_allclose(row[3:5], [0, written], atol=0.02)
        assert row[5] > 0.05
        assert estimator.vote(str(tmp_path / "scan.zarr"), (0, 0, 0)) is None


def test_tables_follow_from_the_bundled_votes():
    reference = centres.official()
    assert len(reference) == 7
    with np.load(centres.VOTES) as data:
        votes = {s: data[s] for s in reference}
    alignment, trust, count = centres.learn(votes, reference)
    np.testing.assert_allclose(alignment, estimator.ALIGNMENT, atol=6e-4)
    np.testing.assert_allclose(trust, estimator.TRUST, atol=6e-4)
    used = [centres.outside(s, v).sum() for s, v in votes.items()]
    assert 3000 < count <= sum(used)


def test_every_evaluation_scroll_has_a_centre():
    volumes = json.loads((BASE / "docs" / "volumes.json").read_text())
    for scroll, item in volumes.items():
        u = Umbilicus.read(BASE / "umbilicus" / (scroll + ".json"))
        depth, *size = item["shape_zyx"]
        assert u.points[0, 0] < depth / 3 and u.points[-1, 0] > depth * 0.75
        assert np.all(u.points[:, 1:] > 0) and np.all(u.points[:, 1:] < size)
