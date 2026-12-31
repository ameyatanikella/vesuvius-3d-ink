"""Lossless storage for local benchmark fields with a checksum for each prediction."""

import hashlib
import json
from pathlib import Path

import numpy as np
from numcodecs import Blosc

from ink.spec import SUPPORT
from ink.stream import RECORD, atomic_json

from .input import filename

SHAPE = (SUPPORT // 2,) * 3
CODEC = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE)


def path(folder, key):
    return Path(folder) / (filename(key) + ".blosc")


def ready(folder, key):
    f = path(folder, key)
    return f.is_file() and f.with_suffix(".json").is_file()


def write(folder, key, dense, stats):
    f = path(folder, key)
    if dense.dtype != RECORD or dense.shape != SHAPE:
        raise ValueError("Incorrect benchmark field")
    data = CODEC.encode(np.ascontiguousarray(dense))
    temp = f.with_suffix(".part")
    temp.write_bytes(data)
    temp.replace(f)
    atomic_json(f.with_suffix(".json"), {**stats, "field_sha256": hashlib.sha256(data).hexdigest()})


def read(folder, key):
    f = path(folder, key)
    meta = json.loads(f.with_suffix(".json").read_text())
    data = f.read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["field_sha256"]:
        raise ValueError("Prediction checksum mismatch at " + str(f))
    result = np.empty(SHAPE, dtype=RECORD)
    CODEC.decode(data, out=result)
    return result
