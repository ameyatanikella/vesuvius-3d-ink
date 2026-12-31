"""Out-of-core crop prediction with local support and weighted overlap-add."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import OrderedDict
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import zarr

from .center import tile_center
from .spec import HALO, SIDE, STEP, SUPPORT, VERSION

PAD = (SIDE - STEP) // 2
RECORD = np.dtype([("prob", "u1"), ("weight", "<f2")])


class ReadCache(zarr.storage.WrapperStore):
    """A read-through LRU for remote objects that also outlasts short network failures."""

    def __init__(self, store, limit_mib=512):
        super().__init__(store)
        self.limit = int(limit_mib * 1024**2)
        self.items = OrderedDict()
        self.size = self.hits = self.misses = 0

    async def fetch(self, key, prototype, byte_range=None):
        # Every HTTP or S3 client raises its own errors for a dropped connection.
        for wait in (1, 2, 4, 8, 16):
            try:
                return await self._store.get(key, prototype, byte_range)
            except Exception:  # noqa: BLE001
                await asyncio.sleep(wait)
        return await self._store.get(key, prototype, byte_range)

    async def get(self, key, prototype, byte_range=None):
        if byte_range is not None:
            return await self.fetch(key, prototype, byte_range)
        index = (key, prototype.buffer)
        if index in self.items:
            self.hits += 1
            self.items.move_to_end(index)
            return self.items[index]
        self.misses += 1
        obj = await self.fetch(key, prototype)
        if obj is not None and 0 < len(obj) <= self.limit:
            previous = self.items.pop(index, None)
            if previous is not None:
                self.size -= len(previous)
            self.items[index] = obj
            self.size += len(obj)
            while self.size > self.limit:
                self.size -= len(self.items.popitem(last=False)[1])
        return obj


def open_store(path, cache_mib=0):
    """Wrap a public S3 or HTTPS address. A local path is returned as it is."""
    if path.startswith("s3://"):
        options = {"storage_options": {"anon": True}}
    elif path.startswith(("https://", "http://")):
        options = {}
    else:
        return path
    return ReadCache(zarr.storage.FsspecStore.from_url(path, read_only=True, **options), cache_mib)


def read_source(path, cache_mib=512):
    """Open an uncompressed NumPy array, a Zarr array or level 0 of an OME-Zarr."""
    path = str(path)
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r", allow_pickle=False)
    root = zarr.open(open_store(path, cache_mib), mode="r")
    return root if isinstance(root, zarr.Array) else root["0"]


def validate(shape, pitch, roi, stride):
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("Expected a nonempty z,y,x volume.")
    if not 0 < pitch <= 2500 / SIDE:
        raise ValueError("256 voxels must span at most 2.5 mm. Use the listed native scan pitch.")
    if stride not in (1, 2, 4):
        raise ValueError("Unsupported output stride.")
    bounds = np.asarray(roi if roi is not None else [0, 0, 0, *shape], dtype=np.int64).reshape(2, 3)
    lo, hi = bounds
    if np.any(lo < 0) or np.any(hi > shape) or np.any(hi <= lo):
        raise ValueError("Requested ROI is empty or outside the input volume.")
    return bounds


def tiles_for_region(shape, bounds):
    """Half-open ranges of output cores and the number covering the source."""
    return bounds[0] // STEP, (bounds[1] + STEP - 1) // STEP, (np.array(shape) + STEP - 1) // STEP


def source_cube(source, key):
    """Read at most 256 real voxels per axis. Mirror only at the volume boundary."""
    start = np.asarray(key) * STEP - PAD
    end = start + SIDE
    lo = np.maximum(start, 0)
    hi = np.minimum(end, source.shape)
    region = tuple(map(slice, lo, hi))
    x = np.asarray(source[region])
    pads = np.stack([lo - start, end - hi], axis=1)
    if pads.any():
        x = np.pad(x, pads, mode="reflect")
    if x.shape != (SIDE,) * 3:
        raise RuntimeError(f"Invalid CT read for tile {key}: {x.shape}")
    return x


def encode(pair):
    values, w = pair
    if not (np.isfinite(values).all() and np.isfinite(w).all() and (w >= 0).all()):
        raise ArithmeticError("Invalid predicted ink or blending weight.")
    block = np.empty(values.shape, dtype=RECORD)
    block["prob"] = np.rint(255 * values.clip(0, 1)).astype("u1")
    block["weight"] = w
    return block


def blend(key, shape, stride, tile, roi=None):
    """Combine only the overlapping subarrays, without spatial post-processing."""
    origin = np.asarray(key) * STEP
    size = STEP // stride
    weighted = np.zeros((size,) * 3, np.float32)
    weights = np.zeros_like(weighted)
    for delta in product((-1, 0, 1), repeat=3):
        neighbor = tuple(i + j for i, j in zip(key, delta))
        if any(i < 0 or i * STEP >= s for i, s in zip(neighbor, shape)):
            continue
        start = (np.asarray(neighbor) * STEP - HALO - origin) // stride
        end = start + SUPPORT // stride
        lo = np.maximum(start, 0 if roi is None else roi[0])
        hi = np.minimum(end, size if roi is None else roi[1])
        if np.any(lo >= hi):
            continue
        src = tuple(map(slice, lo - start, hi - start))
        dst = tuple(map(slice, lo, hi))
        item = tile(neighbor)
        if item is None:
            continue
        piece = item[src]
        w = piece["weight"].astype(np.float32)
        weighted[dst] += piece["prob"] * w
        weights[dst] += w
    np.divide(weighted, weights, where=weights > 0, out=weighted)
    return np.rint(weighted).clip(0, 255).astype("u1")


class TileCache:
    """Bound storage by keeping a rolling set of axial planes in each XY band."""

    def __init__(self, path, source, detector, stride, umbilicus=None, origin=(0, 0, 0)):
        self.path = path
        self.source = source
        self.detector = detector
        self.stride = stride
        self.umbilicus = umbilicus
        self.origin = origin
        self.paths = {}
        self.loaded = OrderedDict()
        self.count = 0
        self.blank = 0

    def __call__(self, key):
        if key not in self.paths:
            cube = source_cube(self.source, key)
            if cube.max() == cube.min():
                self.paths[key] = None
                self.blank += 1
            else:
                target = self.path / ("_".join(map(str, key)) + ".npy")
                dense = self.detector(cube, self.stride, self.offset(key))
                if dense.shape != (2,) + (SUPPORT // self.stride,) * 3:
                    raise RuntimeError("Incorrect prediction field dimensions.")
                np.save(target, encode(dense), allow_pickle=False)
                self.paths[key] = target
                self.count += 1
        if self.paths[key] is None:
            return None
        if key not in self.loaded:
            self.loaded[key] = np.load(self.paths[key], mmap_mode="r", allow_pickle=False)
            if len(self.loaded) > 64:
                self.loaded.popitem(last=False)
        self.loaded.move_to_end(key)
        return self.loaded[key]

    def offset(self, key):
        """Where the scroll centre lies relative to this crop. Nothing else is passed on."""
        if self.umbilicus is None:
            return None
        return self.umbilicus.offset(tile_center(key, self.origin))

    def retire(self, z):
        for k in list(self.paths):
            if k[0] < z:
                self.loaded.pop(k, None)
                p = self.paths.pop(k)
                if p is not None:
                    p.unlink()


def metadata(pitch, stride):
    axes = [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"]
    transforms = [
        {"type": "scale", "scale": [pitch * stride] * 3},
        {"type": "translation", "translation": [pitch * (stride - 1) / 2] * 3},
    ]
    return [
        {
            "version": "0.4",
            "name": "ink",
            "axes": axes,
            "datasets": [{"path": "0", "coordinateTransformations": transforms}],
        }
    ]


def atomic_json(path, data):
    # Independent workers can observe the last completion marker simultaneously.
    with NamedTemporaryFile(dir=path.parent, mode="w", suffix=".part", delete=False) as f:
        json.dump(data, f, sort_keys=True, indent=2)
        f.write("\n")
    Path(f.name).replace(path)


def run_volume(
    source,
    output,
    detector,
    *,
    source_id,
    pitch,
    roi=None,
    stride=2,
    band=12,
    scratch=None,
    resume=False,
    model_id=VERSION,
    worker=0,
    workers=1,
    prepare=False,
    umbilicus=None,
    origin=(0, 0, 0),
):
    """Write a sparse, globally registered OME-Zarr. Completed bands can resume."""
    shape = tuple(map(int, source.shape))
    if band < 1:
        raise ValueError("Band width must be positive.")
    if not 0 <= worker < workers:
        raise ValueError("Worker indices start at zero and must be below the worker count.")
    if prepare and resume:
        raise ValueError("Preparation needs a new output directory.")
    if workers > 1 and not (prepare or resume):
        raise ValueError("Initialize the shared output before starting workers.")
    bounds = validate(shape, pitch, roi, stride)
    start, stop, _ = tiles_for_region(shape, bounds)
    # Output cells cover the raw voxels [i*stride, (i+1)*stride).
    low, high = bounds[0] // stride, (bounds[1] + stride - 1) // stride
    dims = tuple(math.ceil(s / stride) for s in shape)
    output = Path(output)
    job = {
        "source": source_id,
        "shape": list(shape),
        "roi": bounds.tolist(),
        "stride": stride,
        "pitch_um": pitch,
        "band": band,
        "workers": workers,
        "version": model_id,
        "umbilicus": None if umbilicus is None else umbilicus.digest,
        "origin": [int(i) for i in origin],
    }
    state = output / "_ink"
    if output.exists():
        if not resume:
            raise FileExistsError("Output exists. Choose a new directory or resume a matching run.")
        if not (state / "job.json").exists() or json.loads((state / "job.json").read_text()) != job:
            raise ValueError("Cannot resume because the job description differs.")
        group = zarr.open_group(str(output), mode="r+")
        arr = group["0"]
        if tuple(arr.shape) != dims or arr.dtype != np.uint8 or arr.chunks != (STEP // stride,) * 3:
            raise ValueError("Output shape, dtype or chunk size differs.")
    else:
        if workers > 1 and not prepare:
            raise FileNotFoundError("Prepare the shared output before launching workers.")
        output.parent.mkdir(parents=True, exist_ok=True)
        group = zarr.open_group(str(output), mode="w-", zarr_format=2)
        arr = group.create_array(
            "0", shape=dims, chunks=(STEP // stride,) * 3, dtype="u1", fill_value=0
        )
        group.attrs["multiscales"] = metadata(pitch, stride)
        group.attrs["ink"] = {k: v for k, v in job.items() if k != "source"}
        state.mkdir()
        atomic_json(state / "job.json", job)
    if prepare:
        print(f"Prepared {output} for {workers} workers.", flush=True)
        return arr
    if scratch is not None:
        Path(scratch).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    total = 0
    band_index = -1
    for y in range(start[1], stop[1], band):
        for x in range(start[2], stop[2], band):
            # All writes are to complete or ROI-clipped non-overlapping Zarr chunks.
            # Neighboring predictions used in the halo are independently reconstructed.
            band_index += 1
            if band_index % workers != worker:
                continue
            with TemporaryDirectory(prefix="ink-", dir=scratch) as tmp:
                cache = TileCache(Path(tmp), source, detector, stride, umbilicus, origin)
                for z in range(start[0], stop[0]):
                    marker = state / f"{z}_{y}_{x}.ok"
                    if not marker.exists():
                        for yy in range(y, min(y + band, stop[1])):
                            for xx in range(x, min(x + band, stop[2])):
                                k = (z, yy, xx)
                                o = np.array(k) * (STEP // stride)
                                a = np.maximum(o, low)
                                b = np.minimum(o + STEP // stride, high)
                                block = blend(k, shape, stride, cache, (a - o, b - o))
                                segment = block[tuple(map(slice, a - o, b - o))]
                                if resume or segment.any():
                                    arr[tuple(map(slice, a, b))] = segment
                        marker.touch()
                        print(
                            f"Completed band z={z} y={y} x={x} with {cache.count} predicted "
                            f"and {cache.blank} empty crops so far in this XY band",
                            flush=True,
                        )
                    cache.retire(z)
                total += cache.count
                cache.loaded.clear()
    (state / f"worker_{worker}.ok").touch()
    if all((state / f"worker_{i}.ok").exists() for i in range(workers)):
        atomic_json(state / "complete.json", {"complete": True, "version": model_id})
    print(
        f"Wrote {output} in {time.perf_counter() - t0:.1f} s, {total} neural crop evaluations this invocation."
    )
    return arr
