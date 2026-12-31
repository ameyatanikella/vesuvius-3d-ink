"""Show detector output on two papyrus sheets in the reserved region of PHerc. 1447.

The sheets were followed through the CT after the detector had been frozen. They only
lay the output out as a flat image and never reach the detector. Nodes are native voxels
in z, y, x order, 16 voxels apart, with rows down the page and columns in reading
direction. Torn places are not a number.
"""

import argparse
from pathlib import Path

import numpy as np
import zarr
from PIL import Image
from scipy import ndimage as nd

SHEETS = Path(__file__).with_name("p1447-sheets.npz")
NODE = 16
STEP = 2
SHIFTS = (-4, -2, 0, 2, 4)


def surface(nodes):
    """Positions and unit normals at every second voxel, with a mask of intact places."""
    good = np.isfinite(nodes).all(-1)
    nearest = nd.distance_transform_edt(~good, return_distances=False, return_indices=True)
    nodes = nodes[tuple(nearest)]
    at = np.indices([(n - 1) * NODE // STEP for n in good.shape]) * STEP / NODE
    mask = nd.map_coordinates(good.astype("f"), at, order=1) > 0.5
    p = np.stack([nd.map_coordinates(c, at, order=1) for c in np.moveaxis(nodes, -1, 0)], -1)
    p = nd.gaussian_filter(p, (4, 4, 0), mode="nearest")
    normal = np.cross(*np.gradient(p, axis=(0, 1)))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    return p, normal, mask


def render(volume, roi, stride, nodes):
    """Mean of five samples from -4 to +4 native voxels along the normal, from 0 to 1."""
    p, normal, mask = surface(nodes)
    mask &= ((p >= np.add(roi[0], 4)) & (p < np.subtract(roi[1], 4))).all(-1)
    image = np.zeros(mask.shape, "f")
    if not mask.any():
        return image, mask
    p, normal = p[mask], normal[mask]
    low = np.maximum((p.min(0) - 8) // stride, 0).astype(int)
    high = (p.max(0) + 8).astype(int) // stride + 2
    block = volume[tuple(map(slice, low, high))]
    for shift in SHIFTS:
        # Output cell i covers native voxels stride * i to stride * i + stride - 1.
        at = (p + shift * normal - (stride - 1) / 2) / stride - low
        sample = nd.map_coordinates(block, at.T, output="f", order=1, mode="nearest")
        image[mask] += sample / (255 * len(SHIFTS))
    return image, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("volume", help="Output of infer.py on PHerc. 1447")
    parser.add_argument("image", help="New PNG, sheet 1 above sheet 2")
    args = parser.parse_args()
    group = zarr.open_group(args.volume, mode="r")
    job = group.attrs["ink"]
    sheets = np.load(SHEETS)
    if job["shape"] != sheets["shape"].tolist() or any(job["origin"]):
        raise ValueError("Expected output for the full PHerc. 1447 scan.")
    rows = []
    for name in ["sheet1", "sheet2"]:
        image, mask = render(group["0"], job["roi"], job["stride"], sheets[name])
        print(f"{name}: {mask.mean():.0%} of the sheet covered, highest score {image.max():.2f}")
        rows.append((np.clip((image - 0.08) / 0.55, 0, 1) * 255).astype("u1"))
    Image.fromarray(np.concatenate(rows)).save(args.image)


if __name__ == "__main__":
    main()
