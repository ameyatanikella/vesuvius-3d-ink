# Model provenance and training regions

## Submitted detector

**No network was trained for this entry.** It uses two published checkpoints, Reader V3 and Reader V4, both explicitly listed as permitted in the [3D Ink Detection Prize rules](https://scrollprize.org/prizes#3d-ink-detection-prize). The geometry, fiber measurement, face rule, projection and blending contain a handful of fixed constants and no learned weights. In particular there are no private training labels, fine-tuning, distillation, adapters or learned selectors in this detector. Experimental networks evaluated separately during development do not contribute weights, features or labels.

**Two small tables were learned** for the separate tool that estimates an umbilicus file. They hold 17 numbers and are described [below](#umbilicus-estimator). The detector never reads them.

**The fixed constants were chosen on the development panels** in the [evaluation notes](VALIDATION.md). One of these panels, on PHerc. 358, lies mostly inside a reserved region. The rules allow inspecting predictions and choosing hyperparameters there. No weight was fit to it. The threshold below which a crop is read from both faces was set with that panel in view.

The starting points are Domenico Russo's public checkpoints: [Reader V3, revision aee1d64](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) and [Reader V4, revision 56c942f](https://huggingface.co/domenicor046/reader-v4/tree/56c942feb458384fc0c7848934f67f3c6d393aaf). The exact transformation is implemented by [ink/weights.py](../ink/weights.py). It discards duplicate module aliases and non-inference state, loads each network with strict key and shape checks, and rounds its weights to FP16. There is no optimizer step. Run `python -m ink.weights` to regenerate both files. The author's original training runs are upstream of this starting point.

| Artifact | SHA-256 |
|---|---|
| Original reader-v3.pth | `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a` |
| Included reader-v3-fp16.pt | `014a758b9ba8272041ff6375ef03e8a4f468f2a17b05a2d26fe6c1f6ea043999` |
| Reader V3 sorted tensor keys and bytes | `e25ee958f16476aaf82583ef2017f1d96010c8baaadf9a952a8fc43e9977cbeb` |
| Original reader-v4.pth | `d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb` |
| Included reader-v4-fp16.pt | `b2db6ba6eca24fee7f5d3b18da70785cd9d4637a856ebab6c9bd23d2e5354853` |
| Reader V4 sorted tensor keys and bytes | `4d5509a82ea7dc63308a178876830ce4124f0d699a61546c28c35aebd067b37b` |

File serialization can vary across PyTorch versions. The tensor digest is the mandatory check when loading a compact model.

## Umbilicus estimator

[umbilicus.py](../ink/umbilicus.py) needs to know how closely sheet normals point at the scroll center, and how often the fiber cue names the right side at each strength. Both tables are simple counts over CT crops, compared with the seven official umbilicus files.

- **Sources.** The original volumes of PHerc. 125, 211, 358, 800, 813, 826 and 1203 listed in [volumes.json](volumes.json), at half resolution, and the official umbilicus file of each. No ink labels or ink predictions are involved.
- **Regions.** 3,050 crops of 256³ native voxels. Each lies entirely below two thirds of its scan's height, so none touches a reserved region. [centre-votes.npz](../validation/centre-votes.npz) lists the center of every sampled crop in z, y, x order. It also contains crops from the highest third, which serve only the held-out test and are excluded from the tables by the `outside` function.
- **Reproduction.** `python -m validation.centres` recomputes the tables from that file and repeats the test on scrolls left out one at a time. Add `--collect NEW.npz` to sample the public scans again. A unit test checks that the tables in the code match.

The six estimated files in [umbilicus](../umbilicus) are outputs of this tool on the evaluation scans. Making them is part of inference. It uses the CT of the whole scan and no ink information. Their `metadata` field marks them as estimated.

## Upstream source reconciliation

[Reader V3](https://github.com/DomRusso2/reader-v3) is described as Reader v2 trained further on larger tiles, with the same data and labels. [Reader V4](https://github.com/DomRusso2/reader-v4) describes training on thin centerlines derived from the Reader V3 corpus, with positive-unlabeled learning and a later pass that also used full masks. Both released checkpoints carry the same list of 99 segments. [The exported manifest](../weights/reader-training.json) preserves it together with the training families. [The coordinate table](reader-regions.json) identifies the public surface, raw scan and mesh metadata for each one.

| Scroll | Entries |
|---|---:|
| PHerc. 139 | 34 |
| PHerc. 500 P2 | 18 |
| PHerc. 9 B | 14 |
| PHerc. 814 | 9 |
| PHerc. Paris 4 | 8 |
| PHerc. 1667 | 6 |
| PHerc. 343 P | 6 |
| PHerc. 172 | 4 |

None of these is among the 13 [original evaluation scrolls](volumes.json). A test verifies both the full set of keys and the disjoint scroll sets. Multiple entries can refer to different representations of the same segment. Counts describe checkpoint entries, not unique sheets.

- The [official ink_9um source tables](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um) give 24 aligned and five native PHerc. 139 entries. The aligned inputs use level 2 in the plane, with fourfold averaging through depth. Some legacy winding names differ from the names of the public segments. We used the explicit table mappings.
- The [Reader native labels, revision 112fe71](https://huggingface.co/datasets/domenicor046/reader-v2-labels/tree/112fe71eb71bcd382a793f61bb53ab4b18313b47) supply 70 additional entries. Their public manifest records volume and teacher-map keys. Shortened checkpoint names were resolved by unique prefix match within the same scroll. These masks include labels derived from model predictions.
- Every `source_surface` URI identifies a surface volume on the public Vesuvius data server. The label canvas covers the half-open range from `[0,0,0]` to `label_canvas_shape_zyx`. The original mask plane is `label_z`. The supervision masks further restrict the annotated area.
- `mesh_bbox_zyx` is the public mesh bounding box, reordered from x, y, z to z, y, x in native coordinates of `source_ct`. The outer boxes in `conservative_ct_bounds_zyx` are half-open. They include margins of 96 voxels on the high-resolution scans and 32 on the native scans to cover normal sampling. Intersect these bounds with the corresponding volume extent. They deliberately overstate coverage. The original checkpoint does not contain a per-minibatch list of sampled voxels.

The public diagnostic windows in [the evaluation notes](VALIDATION.md) are used only for testing, visual inspection and comparing fixed settings. No checkpoint is fit to them. Meshes and published prediction maps used for assessment never enter the detector.

## Attribution and licensing

- Original detector code is released under [MIT](../LICENSE).
- Credit for Reader V3 and Reader V4, their public weights and training research goes to Domenico Russo. See the MIT notices of [Reader V3](LICENSE-reader-v3) and [Reader V4](LICENSE-reader-v4) and the model repositories for [V3](https://github.com/DomRusso2/reader-v3) and [V4](https://github.com/DomRusso2/reader-v4). The locally stored weights are precision-converted derivatives.
- The inference architecture is compatible with the [Vesuvius Challenge villa implementation](https://github.com/ScrollPrize/villa/tree/c8f498097390750cf514c4029281f332ed863a15/ink-detection). See the [villa MIT notice](LICENSE-villa). The small inference implementation omits trainer and dataset machinery.
- The scans, public geometry and derived diagnostic images are credited to the Vesuvius Challenge and its contributing institutions. Consult the [Vesuvius data portal](https://scrollprize.org/data) and the linked source volumes for terms. The underlying data retain their original terms, including [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) where specified. No CT volume or training raster is bundled with this code.
