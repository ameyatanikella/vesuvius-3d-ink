"""End-to-end checks of registration and recovery using a pointwise test model."""

import json

import numpy as np
import pytest
import zarr

from ink.stream import (
    HALO,
    SIDE,
    STEP,
    SUPPORT,
    blend,
    encode,
    read_source,
    run_volume,
    source_cube,
    validate,
)


def test_invalid():
    assert validate([12, 8, 9], 9.362, None, 1).tolist() == [[0, 0, 0], [12, 8, 9]]
    for pitch in [0, -1, np.nan, np.inf, 2500 / 256 + 1.0e-9]:
        with pytest.raises(ValueError):
            validate([32, 32, 32], pitch, None, 1)
    for shape in [[0, 10, 10], [32, 12]]:
        with pytest.raises(ValueError):
            validate(shape, 9, None, 1)
    for roi in [[0, 0, 0, 5, 11, 8], [5, 1, 0, 5, 2, 3], [-1, 0, 0, 3, 3, 3]]:
        with pytest.raises(ValueError):
            validate([10, 10, 10], 9, roi, 2)
    with pytest.raises(ValueError):
        validate([10, 10, 10], 9, None, 3)
    with pytest.raises(ArithmeticError):
        encode((np.array([np.nan]), np.ones(1)))


def test_cube_footprint():
    class Source:
        shape = (800,) * 3

        def __getitem__(self, slices):
            assert slices == (slice(64, 320), slice(192, 448), slice(320, 576))
            return np.zeros((256,) * 3, np.uint8)

    assert source_cube(Source(), (1, 2, 3)).shape == (256,) * 3
    x = np.arange(1, 18).reshape(1, 17, 1)
    c = source_cube(x, (0, 0, 0))
    np.testing.assert_array_equal(c[64, 64:81, 64], x.ravel())
    assert c[64, 63, 64] == 2
    assert c.shape == (256,) * 3


def test_inputs(tmp_path):
    x = np.arange(60, dtype="u1").reshape(3, 4, 5)
    np.save(tmp_path / "a.npy", x)
    zarr.save_array(str(tmp_path / "b.zarr"), x)
    zarr.open_group(str(tmp_path / "c.zarr"), mode="w", zarr_format=2).create_array("0", data=x)
    for name in ("a.npy", "b.zarr", "c.zarr"):
        np.testing.assert_array_equal(read_source(tmp_path / name)[:], x)


def echo(cube, stride, offset):
    assert cube.shape == (SIDE,) * 3 and offset is None
    start = (SIDE - SUPPORT) // 2
    a = cube[(slice(start, start + SUPPORT, stride),) * 3]
    return np.stack([a.astype("f") / 255, np.ones_like(a, "f")])


def test_output_recovery_and_roi(tmp_path):
    x = np.random.default_rng(454).integers(0, 256, (263, 135, 73), dtype="u1")
    run = {"source_id": "deterministic", "pitch": 9.362, "band": 2, "stride": 4}
    out = tmp_path / "ink.ome.zarr"
    full = run_volume(x, out, echo, **run)
    np.testing.assert_array_equal(full[:], x[::4, ::4, ::4])
    group = zarr.open_group(str(out), mode="r")
    trans = group.attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    np.testing.assert_allclose(trans[0]["scale"], [9.362 * 4] * 3)
    np.testing.assert_allclose(trans[1]["translation"], [9.362 * 1.5] * 3)
    assert json.loads((out / "_ink" / "complete.json").read_text())["complete"]
    with pytest.raises(FileExistsError):
        run_volume(x, out, echo, **run)
    with pytest.raises(ValueError):
        run_volume(x, out, echo, resume=True, model_id="other model", **run)

    def fail(*args):
        raise AssertionError("Finished bands were recomputed.")

    run_volume(x, out, fail, resume=True, **run)
    roi = [9, 24, 9, 256, 134, 53]
    partial = tmp_path / "part.zarr"
    calls = 0

    def sometimes_fail(a, b, c):
        nonlocal calls
        calls += 1
        if calls == 5:
            raise RuntimeError("Interrupted")
        return echo(a, b, c)

    with pytest.raises(RuntimeError, match="Interrupted"):
        run_volume(x, partial, sometimes_fail, roi=roi, **run)
    assert not (partial / "_ink" / "complete.json").exists()
    a = run_volume(x, partial, echo, roi=roi, resume=True, **run)
    z = np.zeros_like(full[:])
    z[2:64, 6:34, 2:14] = full[2:64, 6:34, 2:14]
    np.testing.assert_array_equal(a[:], z)


@pytest.mark.parametrize("stride", [1, 2, 4])
def test_overlap(stride):
    dim = SUPPORT // stride
    blocks = [
        encode((np.full((dim,) * 3, x, "f"), np.full((dim,) * 3, w, "f")))
        for x, w in ((0, 1), (1, 2))
    ]
    result = blend((0, 0, 0), (256, 88, 77), stride, lambda k: blocks[k[0]])
    assert np.all(result[: (STEP - HALO) // stride] == 0)
    assert np.all(result[(STEP - HALO) // stride :] == 170)


def test_masked_volume(tmp_path):
    def fail(*args):
        raise AssertionError("A constant tile reached the network.")

    y = run_volume(
        np.zeros((31, 42, 183), "u1"),
        tmp_path / "blank",
        fail,
        source_id="blank",
        pitch=8.64,
        stride=4,
    )
    assert not y[:].any()


def test_avoid_irrelevant_neighbors():
    seen = []

    def record(k):
        seen.append(k)

    blend((2, 3, 4), (900, 900, 900), 2, record, roi=(np.full(3, 20), np.full(3, 44)))
    assert seen == [(2, 3, 4)]


def test_cache(tmp_path):
    import asyncio

    from zarr.core.buffer import default_buffer_prototype

    from ink.stream import ReadCache

    path = tmp_path / "read"
    path.mkdir()
    (path / "a").write_bytes(b"12345")
    (path / "b").write_bytes(b"67890")
    cache = ReadCache(zarr.storage.LocalStore(path, read_only=True), limit_mib=7 / 1024**2)

    async def read():
        prototype = default_buffer_prototype()
        for k in ["a", "a", "b", "b", "a"]:
            result = await cache.get(k, prototype)
            assert result.to_bytes() == (path / k).read_bytes()
        assert (cache.hits, cache.misses, cache.size) == (2, 3, 5)

    asyncio.run(read())


def test_dropped_connections_are_retried(tmp_path, monkeypatch):
    import asyncio

    from zarr.core.buffer import default_buffer_prototype

    from ink.stream import ReadCache

    class Dropped(Exception):
        """HTTP clients raise errors that are not an OSError."""

    class Flaky(zarr.storage.WrapperStore):
        calls = 0

        async def get(self, key, prototype, byte_range=None):
            self.calls += 1
            if self.calls <= failures:
                raise Dropped
            return await super().get(key, prototype, byte_range)

    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    (tmp_path / "a").write_bytes(b"12345")

    async def read(byte_range=None):
        flaky = Flaky(zarr.storage.LocalStore(tmp_path, read_only=True))
        return await ReadCache(flaky, 0).get("a", default_buffer_prototype(), byte_range)

    failures = 2
    assert asyncio.run(read()).to_bytes() == b"12345" and waits == [1, 2]
    failures = 5
    ends = zarr.abc.store.RangeByteRequest(1, 3)
    assert asyncio.run(read(ends)).to_bytes() == b"23"
    failures = 6
    with pytest.raises(Dropped):
        asyncio.run(read())


def test_real_registry():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    gp = json.loads((root / "docs/volumes.json").read_text())
    meta = json.loads((root / "weights/reader-training.json").read_text())
    entries = json.loads((root / "docs/reader-regions.json").read_text())
    expected = {(a["scroll"], a["family"], k) for a in meta["datasets"] for k in a["segments"]}
    assert len(gp) == 13 and len(expected) == len(entries) == 99
    assert expected == {(d["scroll"], d["family"], d["segment"]) for d in entries}
    assert not set(gp).intersection(d["scroll"] for d in entries)
    for d in entries:
        assert (
            d["source_volume_id"] in d["source_ct"] and d["source_volume_id"] in d["source_surface"]
        )
        assert d["source_volume_id"] in d["source_mesh_metadata"]
        a, b = d["conservative_ct_bounds_zyx"]
        assert np.all(np.asarray(a) < b)
        assert d["label_canvas_shape_zyx"][0] // 2 == d["label_z"]
    for vol in gp.values():
        validate(vol["shape_zyx"], vol["pitch_um"], None, 2)


def test_parallel_bands_resume(tmp_path):
    """Interleaved workers must produce exactly the same field as a single invocation."""
    from concurrent.futures import ThreadPoolExecutor

    x = np.random.default_rng(36).integers(0, 256, size=(137, 257, 142), dtype="u1")
    job = {
        "source_id": "worker-test",
        "pitch": 8.64,
        "roi": [3, 4, 2, 132, 230, 141],
        "band": 1,
        "stride": 4,
    }
    path = tmp_path / "split"
    single = run_volume(x, tmp_path / "single", echo, **job)
    with pytest.raises(FileNotFoundError):
        run_volume(x, path, echo, **job, workers=3, worker=1, resume=True)
    with pytest.raises(ValueError):
        run_volume(x, path, echo, **job, workers=3, worker=3, prepare=True)
    run_volume(x, path, None, **job, workers=3, prepare=True)
    with pytest.raises(ValueError):
        run_volume(x, path, echo, **job, workers=4, worker=0, resume=True)

    def part(index):
        return run_volume(x, path, echo, **job, workers=3, worker=index, resume=True)

    part(2)
    state = path / "_ink"
    assert (state / "worker_2.ok").exists()
    assert not (state / "complete.json").exists()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(part, [0, 1])
    assert json.loads((state / "complete.json").read_text())["complete"]
    np.testing.assert_array_equal(a[:], single[:])
    np.testing.assert_array_equal(b[:], single[:])
    np.testing.assert_array_equal(part(0)[:], single[:])


def test_resource_estimate():
    from ink.plan import plan, span

    # Native intervals straddling the 40-voxel overlap cutoff.
    for stride in (1, 2, 4):
        for low in [0, 40, 41, 63, 64, 87, 88, 89, 127, 128, 167, 168, 169, 201]:
            for high in (low + 1, 322):
                start = low // stride * stride
                end = (high + stride - 1) // stride * stride
                expected = sum(i * 128 - 40 < end and i * 128 + 168 > start for i in range(3))
                assert span(low, high, 322, stride) == expected
    a = plan((256, 256, 256), (64, 192), band=2)
    assert a["max_crops"] == 8
    b = plan((256, 256, 256), (64, 192), band=1, workers=2)
    assert b["max_crops_per_worker"] == [16, 16]
    with pytest.raises(ValueError):
        plan((1, 256, 256), (0, 3))


def test_scroll_centre_reaches_every_crop(tmp_path):
    """Each crop gets its own displacement to the centre, in the coordinates of the full scan."""
    from ink.center import Umbilicus

    x = np.random.default_rng(5).integers(1, 256, (200, 300, 170), dtype="u1")
    points = np.array([[1000.0, 500.0, 900.0], [1200.0, 700.0, 800.0]])
    origin = (1000, 40, 60)
    seen = {}

    def record(cube, stride, offset):
        seen[tuple(np.round(offset, 6))] = 1
        a = cube[(slice(24, 232, stride),) * 3]
        return np.stack([a.astype("f") / 255, np.ones_like(a, "f")])

    job = {"source_id": "centre", "pitch": 9.362, "stride": 4}
    out = run_volume(x, tmp_path / "a", record, umbilicus=Umbilicus(points), origin=origin, **job)
    np.testing.assert_array_equal(out[:], x[::4, ::4, ::4])
    expected = set()
    for k in np.ndindex(2, 3, 2):
        z, y, x0 = np.array(k) * 128 + 63.5 + origin
        t = (min(z, 1200) - 1000) / 200
        expected.add((round(500 + 200 * t - y, 6), round(900 - 100 * t - x0, 6)))
    assert set(seen) == expected
    with pytest.raises(ValueError):
        run_volume(x, tmp_path / "a", record, resume=True, **job)
