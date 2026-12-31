"""Produce and load compact versions of the explicitly allowed Reader V3 and Reader V4."""

import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

import torch

from .reader import Reader

FOLDER = Path(__file__).resolve().parents[1] / "weights"
MANIFEST = FOLDER / "reader-training.json"
HUB = "https://huggingface.co/domenicor046/{0}/resolve/{1}/{0}.pth"
# In this order they read the smooth and the refined stack of surfaces.
MODELS = {
    "reader-v3": {
        "revision": "aee1d64bced4eb35546348f3d276b9e2a0b99c46",
        "sha256": "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
    },
    "reader-v4": {
        "revision": "56c942feb458384fc0c7848934f67f3c6d393aaf",
        "sha256": "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb",
    },
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def filename(name):
    return FOLDER / f"{name}-fp16.pt"


def signature():
    """Short, stable identifier of both weight files for job records."""
    return "+".join(sha(filename(name))[:16] for name in MODELS)


def compact(name, source):
    """Keep inference tensors only and round them to FP16. Return the record for the manifest."""
    if sha(source) != MODELS[name]["sha256"]:
        raise ValueError(f"Original {name} checkpoint failed SHA-256 verification.")
    data = torch.load(source, map_location="cpu", weights_only=True)
    model = Reader({})
    weights = {k: v for k, v in data["model"].items() if ".all_modules." not in k}
    model.load_state_dict(weights, strict=True)
    FOLDER.mkdir(exist_ok=True, parents=True)
    state = {k: v.detach().half().contiguous() for k, v in model.state_dict().items()}
    output = filename(name)
    torch.save(state, output)
    # A tensor digest is independent of PyTorch's serialization version.
    print("compact", output, output.stat().st_size, "bytes", tensor_digest(state))
    datasets = [
        {
            "scroll": "PHerc" + s["sampling_scroll"],
            "family": s["source_family"],
            "segments": s["segments"],
        }
        for s in data["config"]["datasets"]
    ]
    return {
        "source": HUB.format(name, MODELS[name]["revision"]),
        "source_model": "domenicor046/" + name,
        "original_sha256": MODELS[name]["sha256"],
        "released_step": data["step"],
        "model_weights_sha256": tensor_digest(state),
    }, datasets


def tensor_digest(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode("utf8") + b"\0")
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_reader(device, name):
    path = filename(name)
    if not path.is_file():
        raise FileNotFoundError("Run python -m ink.weights to prepare the released weights.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = json.loads(MANIFEST.read_text())["models"][name]["model_weights_sha256"]
    if tensor_digest(state) != expected:
        raise ValueError(f"Compact {name} weight checksum mismatch.")
    model = Reader({})
    model.load_state_dict(state, strict=True)
    return model.to(
        device=device, dtype=torch.float32 if str(device) == "cpu" else torch.float16
    ).eval()


def load_readers(device):
    """Both networks, in the order predict_crop expects them."""
    return tuple(load_reader(device, name) for name in MODELS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        help="Folder with the original reader-v3.pth and reader-v4.pth. "
        "Otherwise download the pinned releases.",
    )
    args = parser.parse_args()
    records, manifests = {}, []
    with tempfile.TemporaryDirectory() as folder:
        for name, info in MODELS.items():
            path = (args.source or Path(folder)) / f"{name}.pth"
            if args.source is None:
                urllib.request.urlretrieve(HUB.format(name, info["revision"]), path)
            records[name], datasets = compact(name, path)
            manifests.append(datasets)
    if any(m != manifests[0] for m in manifests):
        raise ValueError("The two checkpoints list different training data.")
    MANIFEST.write_text(json.dumps({"models": records, "datasets": manifests[0]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
