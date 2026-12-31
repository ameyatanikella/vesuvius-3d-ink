"""Scroll centre per z-slice. This is the one input from outside a crop, as the rules allow."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .spec import STEP


@dataclass(frozen=True)
class Umbilicus:
    """Control points sorted along z, in native voxels and z, y, x order."""

    points: np.ndarray
    digest: str = "unnamed"

    def __post_init__(self):
        p = np.asarray(self.points, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 1 or not np.isfinite(p).all():
            raise ValueError("Expected at least one finite z, y, x control point")
        # Average repeated slices so that the interpolation is well defined.
        z, index = np.unique(p[:, 0], return_inverse=True)
        count = np.bincount(index)
        mean = [np.bincount(index, p[:, i]) / count for i in (1, 2)]
        object.__setattr__(self, "points", np.stack([z, *mean], axis=1))

    @classmethod
    def read(cls, path):
        """Read the JSON format of the public umbilicus files."""
        raw = Path(path).read_bytes()
        points = json.loads(raw)["control_points"]
        return cls(
            np.array([[p["z"], p["y"], p["x"]] for p in points], dtype=np.float64),
            hashlib.sha256(raw).hexdigest(),
        )

    def at(self, z):
        """Linear interpolation. The first and last points extend to the ends of the scan."""
        return np.array([np.interp(z, self.points[:, 0], self.points[:, i]) for i in (1, 2)])

    def offset(self, center):
        """In-slice y, x displacement from a crop centre to the scroll centre."""
        z, y, x = np.asarray(center, dtype=np.float64)
        return self.at(z) - (y, x)


def tile_center(key, origin=(0, 0, 0)):
    """Native coordinate of the centre of the 256-voxel crop with this grid key."""
    return np.asarray(key) * STEP + (STEP - 1) / 2 + np.asarray(origin)
