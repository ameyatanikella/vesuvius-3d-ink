"""Run the 3D ink detector at native resolution. See README.md for usage."""

import argparse
from pathlib import Path

import torch

from ink.center import Umbilicus
from ink.predict import predict_crop
from ink.spec import VERSION
from ink.stream import read_source, run_volume
from ink.weights import load_readers, signature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", help="Local .npy or Zarr array/group, or public S3/HTTPS OME-Zarr")
    p.add_argument("output", type=Path, help="New local OME-Zarr directory")
    p.add_argument(
        "--voxel-um",
        required=True,
        type=float,
        help="Native isotropic pitch, for metadata and crop-size check only",
    )
    center = p.add_mutually_exclusive_group(required=True)
    center.add_argument(
        "--umbilicus",
        type=Path,
        help="JSON file with the scroll centre per z-slice, bundled for the 13 listed scrolls",
    )
    center.add_argument(
        "--no-umbilicus",
        action="store_true",
        help="Choose the reading direction from fibers alone, for scans without a centre file",
    )
    p.add_argument(
        "--origin",
        nargs=3,
        type=int,
        default=(0, 0, 0),
        metavar=("Z", "Y", "X"),
        help="Position of the input array in the full scan, for cutouts only",
    )
    region = p.add_mutually_exclusive_group()
    region.add_argument("--z-range", nargs=2, type=int, metavar=("START", "STOP"))
    region.add_argument("--bbox", nargs=6, type=int, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"))
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument(
        "--batch", type=int, default=5, help="Slabs per network call, use 1 for low memory"
    )
    p.add_argument("--stride", type=int, choices=[1, 2, 4], default=2, help="Output sampling only")
    p.add_argument("--band", type=int, default=12, help="Working XY width in 128-voxel cores")
    p.add_argument("--scratch", type=Path, help="Temporary directory parent on a local SSD")
    p.add_argument(
        "--cache-mib", type=int, default=512, help="RAM limit for remote CT chunks, 0 disables"
    )
    p.add_argument("--resume", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--prepare-shards",
        type=int,
        metavar="N",
        help="Create the shared Zarr and job metadata for N independent workers",
    )
    group.add_argument(
        "--worker",
        nargs=2,
        type=int,
        metavar=("INDEX", "N"),
        help="Run worker INDEX of N on a prepared volume, resuming its bands",
    )
    args = p.parse_args()
    if args.batch < 1 or args.band < 1 or args.cache_mib < 0:
        p.error("Batch and band must be positive. Cache size cannot be negative.")
    preparing = args.prepare_shards is not None
    worker, workers = args.worker or (0, args.prepare_shards if preparing else 1)
    if not 0 <= worker < workers or (preparing and args.resume):
        p.error("Require 0 <= INDEX < N. Prepare a new directory without --resume.")
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    umbilicus = Umbilicus.read(args.umbilicus) if args.umbilicus else None
    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.manual_seed(0)
    source = read_source(args.input, args.cache_mib)
    bounds = args.bbox
    if args.z_range:
        bounds = [args.z_range[0], 0, 0, args.z_range[1], *source.shape[1:]]
    print("Running on", device, "input", source.shape, "ROI", bounds or "whole", flush=True)
    print("Scroll centre from", args.umbilicus or "nothing, using fibers alone", flush=True)
    nets = None if preparing else load_readers(device)

    @torch.inference_mode()
    def detect(cube, stride, offset):
        return predict_crop(nets, cube, args.batch, offset).dense(stride)

    ident = args.input if "://" in args.input else str(Path(args.input).resolve())
    run_volume(
        source,
        args.output,
        detect,
        source_id=ident,
        pitch=args.voxel_um,
        roi=bounds,
        stride=args.stride,
        band=args.band,
        scratch=args.scratch,
        resume=args.resume or args.worker is not None,
        worker=worker,
        workers=workers,
        prepare=preparing,
        model_id=f"{VERSION}-{signature()}-{device}-b{args.batch}",
        umbilicus=umbilicus,
        origin=args.origin,
    )


if __name__ == "__main__":
    main()
