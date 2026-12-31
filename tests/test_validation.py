"""Diagnostic programs stay separate from model code and agree with lattice conventions."""

import numpy as np
import pytest
from scipy import ndimage as nd

pytest.importorskip("tifffile")
pytest.importorskip("requests")
pytest.importorskip("PIL")

from validation import letters
from validation.annotations import auc
from validation.input import chunks, manifest
from validation.windings import average_precision, project, sample_grid, summarize


def test_panel_plans():
    for name, cubes, blocks in [
        ("p211", 324, 875),
        ("p306", 399, 1104),
        ("p841", 63, 306),
        ("p1447", 1184, 2126),
        ("p358", 619, 1094),
    ]:
        cfg = manifest(name)
        keys = cfg.get("keys_zyx") or cfg["windows_zyx"]
        assert len(keys) == len(set(map(tuple, keys))) == cubes
        assert len(chunks(cfg)) == blocks
        assert all(min(k) >= 0 for k in chunks(cfg))
    with pytest.raises(ValueError):
        manifest("../../other")


def test_ct_digests(tmp_path):
    import hashlib

    from validation.input import PANELS, Tiles, checksums, filename, jobs

    combined = {}
    for panel in PANELS:
        for name, cfg in jobs(panel):
            expected = checksums(name)
            assert set(expected) == {filename(k) for k in chunks(cfg)}
            for key, digest in expected.items():
                assert len(bytes.fromhex(digest)) == 32
                assert combined.setdefault((cfg["scroll"], key), digest) == digest
    assert len(combined) == 5926
    key = (7, 3, 6)
    raw = bytes(128**3)
    path = tmp_path / (filename(key) + ".raw")
    path.write_bytes(raw)
    expected = {filename(key): hashlib.sha256(raw).hexdigest()}
    assert not Tiles(tmp_path, expected).get(key).any()
    path.write_bytes(b"1" + raw[1:])
    with pytest.raises(ValueError, match="Unexpected local CT"):
        Tiles(tmp_path, expected).get(key)


def test_sparse_grid():
    rng = np.random.default_rng(210)
    a = rng.integers(256, size=(128, 128, 128), dtype="u1")
    points = rng.uniform(0, 126, (2094, 3)).astype("f")
    points[:6] = [
        [0, 0, 0],
        [63.25, 63.75, 63.5],
        [63.5, 64, 63],
        [64, 63.5, 64],
        [63.999, 122.1, 64.5],
        [98, 1.5, 63.75],
    ]

    def block(k):
        return a[tuple(slice(64 * i, 64 * i + 64) for i in k)]

    scores = sample_grid(points, block)
    expected = nd.map_coordinates(a, points.T, order=1, output=np.float32) / 255
    np.testing.assert_allclose(scores, expected, atol=1e-6)


def test_translated_projection():
    from ink.stream import RECORD

    # A linear ramp in local z should interpolate exactly, including next to a core boundary.
    key = (1, 1, 1)
    data = np.empty((104,) * 3, dtype=RECORD)
    data["prob"] = np.arange(104, dtype="u1")[:, None, None]
    data["weight"] = np.float16(0.75)
    p = np.array([[255, 200, 200], [319, 225, 320], [320, 230, 318], [321, 232, 320]], dtype="f")
    n = np.zeros_like(p)
    n[:, 0] = 1
    offsets = np.arange(-4, 5, 2, dtype="f")
    z = project(p, n, offsets, lambda k: data if k == key else None, {key})
    expected = (p[:, 0][None] + offsets[:, None] - 128 - 24.5) / 2 / 255
    np.testing.assert_allclose(z, expected, atol=1e-6)


def test_binary_metrics():
    y = np.array([True, True, False, False])
    s = np.array([0.9, 0.5, 0.5, 0])
    assert auc(s, y) == pytest.approx(0.875)
    assert average_precision(s, y) == pytest.approx((1 + 2 / 3) / 2)
    assert summarize(y.astype(float), y) == {"auroc": 1.0, "ap": 1.0}
    # Ties must not depend on the arbitrary ordering of same-score points.
    assert summarize(np.ones(4), y) == {"auroc": 0.5, "ap": 0.5}
    with pytest.raises(ValueError):
        summarize(s, np.zeros(4, bool))


def test_compressed_field_checksum(tmp_path):
    from ink.stream import RECORD
    from validation import fields

    key = (6, 8, 9)
    v = np.empty(fields.SHAPE, dtype=RECORD)
    v["prob"] = np.arange(len(v), dtype="u1")[:, None, None]
    v["weight"] = np.linspace(0, 1, len(v), dtype="f2")[:, None]
    assert not fields.ready(tmp_path, key)
    fields.write(tmp_path, key, v, {"time_s": 1.23})
    assert fields.ready(tmp_path, key)
    np.testing.assert_array_equal(fields.read(tmp_path, key), v)
    file = fields.path(tmp_path, key)
    file.write_bytes(file.read_bytes()[:-3])
    with pytest.raises(ValueError, match="checksum"):
        fields.read(tmp_path, key)


def test_review_uses_one_scale_and_no_network(tmp_path):
    import base64
    import io

    from PIL import Image

    from validation.render import save_depth
    from validation.report import build, read_depth

    offsets = np.arange(-6, 7, 2)
    mask = np.ones((32, 32), bool)
    mask[-2:] = False
    gradient = np.linspace(0, 0.7, 32 * 32).reshape(mask.shape)
    field = np.stack([gradient + (i + 6) / 50 for i in offsets])
    save_depth(tmp_path, field, offsets, mask)
    data = read_depth(tmp_path / "depth.npz")
    assert data["size"] == [32, 32] and data["offsets"] == offsets.tolist()

    def decoded(uri):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1]))))

    assert decoded(data["frames"][0])[16, 16] < decoded(data["frames"][-1])[16, 16]
    assert not decoded(data["mean"])[~mask].any()
    np.testing.assert_allclose(decoded(data["mean"]), decoded(data["frames"][3]), atol=1)
    data["revision"] = "test"
    data["label"] = "Test </script> annotation"
    path = tmp_path / "index.html"
    build([data], [], path)
    text = path.read_text()
    assert "@@DATA@@" not in text and "Test </script>" not in text
    assert "fetch(" not in text and "<script src" not in text
    with pytest.raises(ValueError):
        save_depth(tmp_path, field * 2, offsets, mask)


def test_smoke_coverage():
    import json

    from validation.input import BASE
    from validation.smoke import locations

    digests = json.loads((BASE / "smoke-inputs.json").read_text())
    scans = list(locations())
    assert len(scans) == 13 and {row[0] for row in scans} == set(digests)
    for name, entry, key in scans:
        assert key[0] * 128 > entry["shape_zyx"][0] * 2 / 3
        assert len(digests[name]) == 64


def test_real_sheet_pairs_are_reciprocal():
    from validation.windings import adjacent, match_sheets, paired_scores

    p = np.array([[100, 0, 0], [100, 100, 0], [100, 200, 0], [100, 300, 0]], float)
    q = p.copy()
    q[:, 0] += [18, 22, 32, 99]
    n = np.zeros_like(p)
    n[:, 0] = 1
    i, j, d = match_sheets(p, n, q, -n)
    np.testing.assert_array_equal(i, [0, 1, 2])
    np.testing.assert_array_equal(j, i)
    np.testing.assert_allclose(d, [18, 22, 32])
    # Wrong normals, very large gaps and ambiguous matches must be skipped.
    assert not len(match_sheets(p, n, q, np.roll(n, 1, 1))[0])
    p2 = np.concatenate((p, [[100, 0.01, 0]]))
    assert len(match_sheets(p2, np.vstack((n, n[0])), q, n)[0]) == 3
    a, b = np.array([1, 0, 0, 1], bool), np.array([0, 1, 0, 1], bool)
    sa, sb = np.array([0.8, 0.5, 0.1, 0.7]), np.array([0.1, 0.5, 0.2, 0.8])
    s = paired_scores(sa, sb, a, b)
    assert s["correct_sheet"] == 0.75 and s["both_blank"] == 1
    assert s["mean_blank_next_to_ink"] == 0.3 and s["mean_both_blank"] == 0.15
    assert s["balanced_correct_sheet"] == 0.75
    # A rule that always picks one winding appears to work in an imbalanced set.
    y = np.array([True, True, True, False])
    simple = paired_scores(np.ones(4), np.zeros(4), y, ~y)
    assert simple["correct_sheet"] == 0.75 and simple["balanced_correct_sheet"] == 0.5
    assert simple["first_only_inked"] == 3 and simple["second_only_correct"] == 0.0
    single = paired_scores(np.ones(3), np.zeros(3), y[:3], ~y[:3])
    assert "balanced_correct_sheet" not in single
    summary = adjacent((p, n, a, {"test": sa}), (q, -n, b, {"test": sb}))
    assert summary["all"]["test"]["pairs"] == 3
    assert summary["under_24_voxels"]["test"]["correct_sheet"] == 0.75
    assert summary["all"]["block_bootstrap"]["balanced_correct_sheet"]["test"] == [0.75, 0.75]


def test_paired_bootstrap_resamples_blocks():
    from validation.windings import paired_uncertainty

    p = np.array([[0, 0, 0], [0, 5, 0], [0, 133, 0], [0, 200, 0]], float)
    y = np.array([True, False, True, False])
    a = np.array([1.0, 0, 0, 1.0])
    scores = {"mean4": (a, 1 - a), "published_v8in": (a, 1 - a)}
    summary = paired_uncertainty(p, y, ~y, scores)
    assert summary["groups"] == 2 and summary["draws_with_both_directions"] == 5000
    assert summary["balanced_correct_sheet"]["mean4"] == [0.0, 1.0]
    assert summary["mean4_minus_published_v8in"] == [0.0, 0.0]
    assert paired_uncertainty(p, y, y, scores) == {}


def test_false_alarm_schedule():
    from validation.hard import compare, dataset, one, sample
    from validation.input import jobs

    plans = {cfg["scroll"]: cfg["windows_zyx"] for _, cfg in jobs("hard")}
    assert sum(map(len, plans.values())) == 67
    marks = dataset()["marks"]
    assert len(marks) == 68 and sum(m["kind"] == "positive" for m in marks.values()) == 18
    assert all(m["key"] in plans[m["scroll"]] for m in marks.values())
    assert all(128 * (k[0] + 2) < 12944 for k in plans["PHerc0211"])
    raw = np.broadcast_to(np.arange(104, dtype="u1")[:, None, None], (104,) * 3)
    loc = np.array([[60.0, 48.0, 100.0], [180.0, 110.0, 97.0]])
    value = sample(raw, loc, np.array([[1.0, 0.0, 0.0]] * 2))
    np.testing.assert_allclose(value, (loc[:, 0] - 24.5) / 2 / 255, rtol=1e-6)
    yes = one(value, np.array([False, True]))
    no = one(value, np.array([True, False]))
    assert yes["mark_auc"] == 1 and no["mark_auc"] == 0
    assert one(value, np.array([True, True]))["mark_auc"] is None
    rows = [{"detector": v, "kind": k} for v, k in [(yes, "positive"), (no, "negative")]]
    assert compare(rows, "detector", "p90")["case_auc"] == 1.0


def test_letter_render_uses_native_positions():
    rows, columns = np.meshgrid(np.arange(6) * 16 + 20.0, np.arange(7) * 16 + 20.0, indexing="ij")
    nodes = np.stack([np.full(rows.shape, 40.0), rows, columns], -1)
    nodes[0, 0] = np.nan
    # Cell i of a stride-two output is centered on native position 2 i + 0.5.
    volume = np.broadcast_to(np.arange(0, 80, 2, "u1")[:, None, None], (40, 80, 80))
    image, mask = letters.render(volume, [[0, 0, 0], [80, 84, 160]], 2, nodes)
    assert image.shape == (40, 48)
    np.testing.assert_allclose(image[mask], 39.5 / 255, atol=1e-5)
    assert not mask[0, 0] and mask[20, 20]
    assert mask[29].any() and not mask[31:].any()


def test_stored_sheets_lie_in_the_reserved_region():
    sheets = np.load(letters.SHEETS)
    for name in ["sheet1", "sheet2"]:
        nodes = sheets[name]
        good = np.isfinite(nodes).all(-1)
        assert good.mean() > 0.9
        assert nodes[good].min(0)[0] > 16198
        assert (nodes[good] < sheets["shape"]).all()
