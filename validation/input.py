"""Fetch exactly the CT blocks needed for a predeclared benchmark. No surface data are loaded."""

import argparse
import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import requests

BASE = Path(__file__).resolve().parent
CLIENT = threading.local()
PITCH = 128
PANELS = ("p211", "p306", "p841", "p1447", "p358", "hard")


def manifest(panel):
    if panel not in PANELS or panel == "hard":
        raise ValueError("Unknown panel")
    return json.loads((BASE / (panel + ".json")).read_text())


def jobs(panel):
    if panel == "hard":
        plans = json.loads((BASE / "challenge-crops.json").read_text())
        for name, cfg in plans.items():
            yield "hard/" + name, cfg
    else:
        yield panel, manifest(panel)


def filename(k):
    return "_".join(map(str, k))


def around(k):
    for d in product([-1, 0, 1], repeat=3):
        yield tuple(i + j for i, j in zip(k, d))


def octants(k):
    for d in product((0, 1), repeat=3):
        yield tuple(i + j for i, j in zip(k, d))


def chunks(cfg):
    if "windows_zyx" in cfg:
        labeled = set(map(tuple, cfg.get("source_blocks_zyx", [])))
        return sorted(labeled | {key for k in cfg["windows_zyx"] for key in octants(k)})
    return sorted({key for k in cfg["keys_zyx"] for key in around(k)})


def safe_get(url, size=None, digest=None):
    if not hasattr(CLIENT, "session"):
        CLIENT.session = requests.Session()
    for i in range(6):
        try:
            r = CLIENT.session.get(url, timeout=(20, 120))
            r.raise_for_status()
            if size is not None and len(r.content) != size:
                raise OSError("Incorrect size for " + url)
            if digest is not None and hashlib.sha256(r.content).hexdigest() != digest:
                raise OSError("Checksum failed for " + url)
            return r.content
        except (requests.RequestException, OSError):
            if i == 5:
                raise
            time.sleep(min(30, 2**i))


def download(panel, cache, workers):
    if workers < 1:
        raise ValueError("At least one worker is required")
    for name, cfg in jobs(panel):
        download_job(name, cfg, cache, workers)


def checksums(panel):
    path = BASE / (panel.replace("/", "-") + "-blocks.json")
    return json.loads(path.read_text())


def download_job(panel, cfg, cache, workers):
    directory = cache / cfg["scroll"]
    directory.mkdir(exist_ok=True, parents=True)
    all_keys = chunks(cfg)
    expected = checksums(panel)
    if set(expected) != {filename(k) for k in all_keys}:
        raise ValueError("Inconsistent CT manifest for " + panel)

    def verify(k):
        path = directory / (filename(k) + ".raw")
        digest = expected[filename(k)]
        if path.is_file() and path.stat().st_size == PITCH**3:
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Unexpected local CT file " + str(path))
            return True
        return False

    keys = [k for k in all_keys if not verify(k)]
    print(
        panel,
        len(all_keys),
        "required chunks,",
        len(keys),
        "missing,",
        2 * len(keys),
        "MiB",
        flush=True,
    )

    def task(k):
        if verify(k):
            return
        path = directory / (filename(k) + ".raw")
        data = safe_get(
            cfg["volume"] + "/0/" + "/".join(map(str, k)), PITCH**3, expected[filename(k)]
        )
        tmp = path.with_suffix("." + str(os.getpid()) + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(task, keys), 1):
            if i % 25 == 0 or i == len(keys):
                print(panel, i, "/", len(keys), flush=True)


class Tiles:
    """Return a single 256³ CT array. The in-memory cache holds at most 128 raw chunks."""

    def __init__(self, directory, expected=None):
        self.directory = Path(directory)
        self.cache = OrderedDict()
        self.expected = expected
        self.verified = set()

    def get(self, k):
        if k not in self.cache:
            p = self.directory / (filename(k) + ".raw")
            if p.stat().st_size != PITCH**3:
                raise ValueError("Incorrect raw CT chunk size")
            if self.expected is not None and k not in self.verified:
                if hashlib.sha256(p.read_bytes()).hexdigest() != self.expected[filename(k)]:
                    raise ValueError("Unexpected local CT file " + str(p))
                self.verified.add(k)
            self.cache[k] = np.memmap(p, dtype="u1", mode="r", shape=(PITCH,) * 3)
            if len(self.cache) > 128:
                self.cache.popitem(last=False)
        self.cache.move_to_end(k)
        return self.cache[k]

    def aligned_crop(self, k):
        x = np.empty((256,) * 3, "u1")
        for b in octants(k):
            offset = (np.array(b) - k) * PITCH
            x[tuple(map(slice, offset, offset + PITCH))] = self.get(b)
        return x

    def crop(self, k):
        x = np.empty((256,) * 3, "u1")
        for b in around(k):
            offset = (np.array(b) - k) * PITCH + 64
            lo = np.maximum(offset, 0)
            hi = np.minimum(offset + PITCH, 256)
            x[tuple(map(slice, lo, hi))] = self.get(b)[tuple(map(slice, lo - offset, hi - offset))]
        return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=PANELS)
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    download(args.panel, args.cache, args.workers)


if __name__ == "__main__":
    main()
