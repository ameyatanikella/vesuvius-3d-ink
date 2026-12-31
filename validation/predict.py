"""Export predictions on a fixed list of native CT crops, without opening the reference data."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ink.center import Umbilicus
from ink.predict import predict_crop
from ink.spec import VERSION
from ink.stream import atomic_json, encode
from ink.weights import load_readers, signature

from . import fields
from .input import PANELS, Tiles, checksums, jobs

CENTRES = Path(__file__).resolve().parents[1] / "umbilicus"


class ReverseDepth(torch.nn.Module):
    """Diagnostic control. The geometry, face decision and output registration stay fixed."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.flip(2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=PANELS)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["mps", "cpu", "cuda", "auto"], default="auto")
    p.add_argument("--batch", type=int, default=5)
    p.add_argument(
        "--available",
        action="store_true",
        help="Skip crops with missing inputs and report the count",
    )
    p.add_argument(
        "--reverse-control",
        action="store_true",
        help="Reverse the 17 slices on the way into the network for a negative control",
    )
    p.add_argument(
        "--no-umbilicus",
        action="store_true",
        help="Use fibers alone. This is also what happens for scrolls without a bundled file",
    )
    args = p.parse_args()
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.manual_seed(0)
    nets = load_readers(device)
    if args.reverse_control:
        nets = tuple(ReverseDepth(net).eval() for net in nets)
    for name, cfg in jobs(args.panel):
        run(args, name, cfg, device, nets)


def run(args, name, cfg, device, nets):
    data = Tiles(args.cache / cfg["scroll"], checksums(name))
    out = args.output / name
    out.mkdir(parents=True, exist_ok=True)
    centre = CENTRES / (cfg["scroll"] + ".json")
    umbilicus = None if args.no_umbilicus or not centre.is_file() else Umbilicus.read(centre)
    middle = 127.5 if "windows_zyx" in cfg else 63.5
    job = {
        "model": VERSION,
        "weights": signature(),
        "source": cfg["volume"],
        "device": device,
        "batch": args.batch,
        "depth_order": "reversed control" if args.reverse_control else "normal",
        "umbilicus": umbilicus and umbilicus.digest,
    }
    marker = out / "model.json"
    if marker.exists() and json.loads(marker.read_text()) != job:
        raise ValueError("Output belongs to a different configuration.")
    atomic_json(marker, job)
    keys = cfg.get("keys_zyx") or cfg["windows_zyx"]
    missing = 0
    with torch.inference_mode():
        for i, k in enumerate(keys, 1):
            if fields.ready(out, k):
                continue
            t0 = time.perf_counter()
            try:
                cube = data.aligned_crop(k) if "windows_zyx" in cfg else data.crop(k)
            except FileNotFoundError:
                if not args.available:
                    raise
                missing += 1
                continue
            offset = None
            if umbilicus is not None:
                offset = umbilicus.offset(np.array(k) * 128 + middle)
            field = predict_crop(nets, cube, args.batch, offset)
            encoded = encode(field.dense(2))
            stats = {
                "axis": field.faces[0][0].frame.R[0].tolist(),
                "direction": field.score,
                "faces": len(field.faces),
                "time_s": time.perf_counter() - t0,
            }
            fields.write(out, k, encoded, stats)
            print(name, i, "/", len(keys), k, round(stats["time_s"], 3), "s", flush=True)
    print(
        name,
        len(keys) - missing,
        "of",
        len(keys),
        "fields ready,",
        missing,
        "missing CT inputs",
    )


if __name__ == "__main__":
    main()
