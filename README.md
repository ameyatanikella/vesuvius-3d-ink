# 3D ink detection with local sheet coordinates

This entry takes the original, masked 8.64 or 9.362 µm CT scans and writes a registered 3D ink score. Each neural evaluation sees data from **one 256³ cube**. The detector builds two stacks of curved sampling surfaces from the CT, reads the direction of the lines from the papyrus fibers, picks the written face from the side on which the scroll center lies, reads the surfaces with Reader V3 and Reader V4, and maps their combined response back into volume coordinates. The only operation that combines crops is a weighted average of overlapping predictions.

![Letters in the reserved region of PHerc. 1447: the CT, this detector, and a direct surface reading, on two sheets](docs/pherc1447-reserved.png)

*Letters inside a reserved region, on PHerc. 1447 at z 16,913 to 18,392. The columns are two neighboring sheets of papyrus. Top: the CT. Middle: this detector's 3D output, made from single crops without any surface. Bottom: Argus V3, a network fine-tuned from Reader V3, reading the traced surface directly. These are a few letters, not yet a readable line. The evaluation gives [their coordinates and limits](docs/VALIDATION.md#letters-in-a-reserved-region), and the command [below](#see-a-letter-in-a-reserved-region) reproduces the T. On PHerc. 358 the detector marks strokes whose [ink can be seen in the CT itself](docs/VALIDATION.md#ink-that-shows-in-the-ct).*

![A line of text on PHerc. 306 B, read on a traced surface and by this detector](docs/pherc306b.png)

*A line of text on PHerc. 306 B, a closed scroll that neither network was trained on. Above: the public Reader V3 reading on a traced surface. Below: this detector's 3D output, sampled at the same positions. The detector was not given the surface. This scroll is not one of the 13 evaluation scrolls. The [evaluation](docs/VALIDATION.md#known-text) shows more examples.*

The scroll center comes from an umbilicus file, the extra input that the rules allow. [umbilicus](umbilicus) has one for each of the 13 evaluation scrolls.

- [Method and limitations](docs/METHOD.md)
- [Training provenance and licenses](docs/TRAINING.md) and [all 99 source regions](docs/reader-regions.json)
- [Evaluation](docs/VALIDATION.md) and [official rules](https://scrollprize.org/prizes#3d-ink-detection-prize)
- [Input URLs, dimensions and voxel pitch for all 13 scrolls](docs/volumes.json)

**Suggested judging render** uses the mean of five samples from −4 through +4 native voxels along the recto normal. Use trilinear sampling and the output registration below. This recommendation is the same for every scan.

## Install

Use Python 3.12 and a local SSD. The compact weights of both readers are included. `shasum -a 256 -c SHA256SUMS` checks every file. For an NVIDIA machine, install the PyTorch wheel for its CUDA version before installing the other requirements.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python infer.py --help
```

The runner selects CUDA, Apple MPS, then CPU in that order. Choose one explicitly with `--device`. It uses FP16 for the neural network on GPU and FP32 on CPU. CPU inference is suitable for small checks. The tested host was an Apple M5 Pro, with Python 3.12, PyTorch 2.16.0, NumPy 2.5.5, SciPy 1.18.1 and Zarr 3.5.0. The requirements allow newer releases. If one of them misbehaves, install these exact versions. CUDA execution remains unverified locally.

## Check a real CT example

From the repository root, run the following commands. The first downloads 27 public chunks, about 54 MiB, checks the assembled cube's SHA-256 and saves it as a local NumPy volume. It uses PHerc. 211, with zero-based origin `[7616, 3648, 2752]` in z, y, x order. This example exercises edge reflection and eight overlapping detector calls. `--origin` tells the runner where the cutout sits in the scan, so that it can look up the scroll center. Leave it out for a full volume.

```sh
python examples/fetch_example.py example.npy --cache example_cache
python infer.py example.npy example.ome.zarr --voxel-um 9.362 --z-range 64 192 \
  --umbilicus umbilicus/PHerc0211.json --origin 7616 3648 2752
python examples/check_example.py example.ome.zarr
```

For offline tests with the supplied weights, run `python -m pip install pytest` followed by `python -m pytest -q tests`.

## See a letter in a reserved region

These commands run the detector on the T in the reserved region of PHerc. 1447 and show the result as an image. The runner reads 324 public CT chunks, about 650 MB, and evaluates 112 crops. That took four and a half minutes on the tested Mac, downloads included.

```sh
python -m pip install -r validation/requirements.txt
python infer.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \
  letters.ome.zarr --voxel-um 8.64 --umbilicus umbilicus/PHerc1447.json \
  --bbox 17060 4277 2381 17678 4602 2765
python -m validation.letters letters.ome.zarr letters.png
```

The image has sheet 1 above sheet 2 and stays black outside the box. The box `16960 3902 2029 18394 5173 3092` covers all the letters in the figure above. It needs 1,430 crops and about 5 GB of chunks. Add `--cache-mib 2048` for it, because the default cache is too small to avoid repeated downloads there.

## Run on a scan

Use the same detector settings on every scroll. Pass the true voxel size in micrometers to validate the crop limit and register the output. The detector receives the CT crop and the direction from the crop to the scroll center. It never receives a scroll identity, pitch, global coordinates, mesh or reference image. Use original masked Zarr level 0, with isotropic voxels in z, y, x order. A local Zarr group, a 3D Zarr array, a numeric NumPy `.npy` array, or a public HTTPS or S3 Zarr URL is accepted. Prefer a local copy for large runs. The runner retries a failed remote read for about half a minute. If it stops after that, repeat the command with `--resume`.

```sh
# Highest third of the original PHerc. 211 volume from a local mirror
python infer.py /data/PHerc0211.zarr out211.ome.zarr --voxel-um 9.362 \
  --umbilicus umbilicus/PHerc0211.json --z-range 12944 19416 --scratch /ssd/temp

# Entire original PHerc. 800 volume
python infer.py /data/PHerc0800.zarr out800.ome.zarr --voxel-um 8.64 \
  --umbilicus umbilicus/PHerc0800.json

# A small central region of one field directly from the public archive
python infer.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr \
  local.ome.zarr --voxel-um 9.362 --umbilicus umbilicus/PHerc0211.json \
  --bbox 7720 3752 2856 7768 3800 2904
```

For a scroll that is not in the list, use its official umbilicus file if one exists, or estimate one first. The estimator reads levels 0, 1 and 5 of the OME-Zarr and takes a minute or two over a fast connection. `--no-umbilicus` runs without any center. The detector then relies on the fibers alone, which picks the wrong face more often.

```sh
python -m ink.umbilicus /data/scan.zarr centre.json
python infer.py /data/scan.zarr out.ome.zarr --voxel-um 9.362 --umbilicus centre.json
```

All ranges use native voxel indices and exclude the upper endpoint. `--bbox` takes `z0 y0 x0 z1 y1 x1`. The region restricts writes. Each contributing detector still receives its full crop of CT context. For resumable processing, repeat the same command with `--resume` and keep the input immutable. Completed z planes within each XY band are skipped. An incompatible job is rejected. Output directories must be new on the first invocation. The default mode uses one writer.

### Optional parallel inference

Large runs can use multiple GPUs. Prepare one shared output folder, then assign each worker a different zero-based index. The following example uses two identical NVIDIA devices. Run the preparation command once, then launch the two worker commands in separate processes. All processes need the same source path, destination path and settings.

```sh
python infer.py /data/PHerc0211.zarr two.ome.zarr --device cuda --voxel-um 9.362 --umbilicus umbilicus/PHerc0211.json --z-range 12944 19416 --prepare-shards 2
CUDA_VISIBLE_DEVICES=0 python infer.py /data/PHerc0211.zarr two.ome.zarr --device cuda --voxel-um 9.362 --umbilicus umbilicus/PHerc0211.json --z-range 12944 19416 --worker 0 2
CUDA_VISIBLE_DEVICES=1 python infer.py /data/PHerc0211.zarr two.ome.zarr --device cuda --voxel-um 9.362 --umbilicus umbilicus/PHerc0211.json --z-range 12944 19416 --worker 1 2
```

Each process writes disjoint XY bands on a local or shared POSIX filesystem. The same neighbor crops are evaluated at the edges of each band. This preserves the overlap rule. Use a separate scratch allocation for each process. Restart a failed worker with its original command. Never run two processes with the same worker index concurrently. The last worker writes `_ink/complete.json`. An offline test checks byte-for-byte equality with a single writer, including interrupted and resumed work, using a deterministic pointwise detector.

## Output and resource planning

Estimate work before opening a large volume. The planner reports an upper bound on crop count per worker, including repeated boundary work, and the raw sizes of the output and temporary buffers. Supply a measured time with `--seconds-per-crop` for a rough runtime projection. On the tested host a crop took 1.3 to 1.7 seconds, up to 2.7 seconds while other programs were running, and about twice as long if it was read from both faces. This estimate assumes every crop needs neural inference and omits I/O and blending time.

```sh
python -m ink.plan PHerc0211 --highest-third --workers 4 --band 12
```

The output is an OME-Zarr v0.4 group, with one Zarr v2 array at `0`. Values are relative ink scores, from 0 to 255. Higher values indicate stronger evidence. Do not treat them as calibrated probabilities. Read `_ink/job.json` for the job record and `_ink/complete.json` for successful completion.

- The default output stride is 2. A cell at index `i` represents input position `2*i + 0.5` on each axis. In general the position is `stride*i + (stride-1)/2`. The multiscale metadata stores the corresponding physical scale and translation in micrometers.
- The array stays in global coordinates even for a small ROI. Each dimension is rounded up. Cells whose native footprint intersects the ROI are included. Unwritten cells read as zero. Use the recorded bounds to distinguish unprocessed space.
- Use `--stride 1` if the downstream renderer expects native indices, or `--stride 4` for quick previews. Use a single setting for all judged runs. The network always sees native resolution.
- `--batch` is the number of curved slabs processed together. Lower it from 5 to 1 on smaller devices. `--cache-mib` limits the in-memory cache for remote input. The default is 512 MiB.
- `--band` limits temporary disk usage. At stride 2 and the default band width of 12, up to three planes of 14 × 14 tiles need roughly 1.85 GiB of temporary SSD space. Stride 1 increases that by a factor of eight. A smaller band uses less scratch space and repeats more evaluations.
- A whole scroll is a large compute job. For example, PHerc. 211 has about 1.23 trillion native voxels. Its stride-two output could occupy 153 GB before compression and blank-space skipping. Time a representative local subvolume and provision a GPU and disk accordingly. Avoid materializing a whole scan in memory.

## Reproduce the model

No training run is needed. To rebuild the compact weights from the pinned, public releases, run `python -m ink.weights`. For an offline conversion use `python -m ink.weights --source FOLDER`, where the folder holds `reader-v3.pth` and `reader-v4.pth`. Both commands replace the three files under `weights/`. The converter verifies the original checkpoints, loads tensors with PyTorch's restricted loader, checks the architecture, exports the FP16 state dictionaries and records their tensor digests. Inference rechecks the digests on every load.

The source code is under the [MIT license](LICENSE). The included checkpoints are adapted from Domenico Russo's [Reader V3](https://github.com/DomRusso2/reader-v3) and [Reader V4](https://github.com/DomRusso2/reader-v4). Read the [third-party notices](docs/TRAINING.md) before reuse. The CT data remain subject to their own license. The five figures under `docs/` and the two surfaces in `validation/p1447-sheets.npz` are derived from the CT, and are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Four of the figures also show the work of others. `siteb.png` uses a reading published by the [Greek Library Team](https://github.com/l-pommeret/PHerc0358-first-letters), `pherc306b.png` uses a Reader V3 image from the Vesuvius Challenge data server, `pherc1447.png` uses predictions and annotations by [Youssef Nader](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces), and `pherc1447-reserved.png` shows our run of [Argus V3](https://huggingface.co/ruiconte/argus-v3).
