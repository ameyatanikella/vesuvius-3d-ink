# Detecting ink in 3D using local sheet coordinates

A small cube of a carbonized scroll still says a lot about the page it came from. Sheet boundaries produce aligned CT gradients. Papyrus is made of two layers of fibers at right angles, and scribes wrote along the fibers of the inner face. In a rolled scroll that face looks toward the center. The detector uses these three facts to work out where each sheet lies, which side carries text and which way the lines run. Two frozen, published ink networks then read the candidate surfaces in the position they were trained on.

## What the detector can see

The input is one 256 × 256 × 256 crop at the scan's native resolution. Side lengths are 2.212 mm at 8.64 µm and 2.397 mm at 9.362 µm. The crop API rejects larger inputs. The volume runner also rejects pitches for which a crop exceeds 2.5 mm. All image statistics, geometry and model responses are computed afresh inside the crop.

The one extra input is the umbilicus, which the [rules](https://scrollprize.org/prizes#3d-ink-detection-prize) allow. It reaches the detector as a single 2D vector: the in-slice displacement from the crop center to the scroll center at that height. It is used only to choose the written face, and through it the text direction. Overlap weights are the only thing that combines results from different crops.

## 1. Find the sheet axis

In [geometry.py](../ink/geometry.py), average 2³ voxel cells, smooth, take spatial gradients and form a structure tensor. Cap the influence of high-energy outliers. Reduce the tensor to a four-voxel grid and smooth at a scale of six native voxels. The leading eigenvector of a center-weighted average is the crop's sheet axis. Project the scanner's axial direction onto the tangent plane to get a provisional in-plane basis.

## 2. Read the fiber grid

The top third of a scroll is often flared or crushed, and its lines of text are no longer level in the scan. [direction.py](../ink/direction.py) measures the turn from the fibers themselves.

- Estimate a local normal in every four-voxel cell with four power iterations, and carry the tangent basis onto that local sheet.
- Take the tangential gradient `(a, b)` at each half-resolution voxel and form its double-angle vector `(a + ib)²`, divided by the local gradient power with a floor. Fibers at any phase and polarity then add up.
- Smooth lightly, double the angle again and sum over the crop. Along-line and across-line fibers now vote for the same grid. A quarter of the phase of the sum is the turn of the fiber grid, within ±45°.

The two fiber families also lie on opposite sides of a sheet. Project the double-angle field onto the measured grid, so that positive values mark one family and negative values the other. Multiply it by the derivative of outlier-clipped gradient power along the local normal, which changes sign across a sheet boundary. The normalized cross-moment is a signed cue: it tells which family lies on which face.

## 3. Choose the written face and the text direction

The cue leaves two consistent readings of a crop: one face with the lines along one fiber family, or the other face with the lines along the other family. The scroll center settles which.

`lean` is the cosine between the sheet axis and the direction to the center, within the slice. The score is `lean + 10 × clip(cue, ±0.03) × cos(2 × turn)`. Its sign gives the face. Fibers can therefore overrule the center only for sheets that run nearly straight at it. Without an umbilicus the cue decides alone, on the assumption that the lines are turned by less than 45°.

Given the face, the sign of the cue shows whether the lines follow the measured grid or need another quarter turn. A very faint cue leaves the text upright. The tangent basis is then rotated so that image rows run down the page, which is how the networks saw their training surfaces.

A score below 0.5 in absolute value means that the cues are faint or contradict each other. This is typical of folded flaps and of sheets that run nearly straight at the center. Such a crop is read from both faces, each with the text direction that fits it. Among 307 crops sampled in the reserved regions of the seven scrolls with an official center, about a quarter fall into this group. Without an umbilicus every crop is read once.

## 4. Recover two local stacks of sheets

Start from 40 trial surfaces six voxels apart. At each node of a regular tangent grid, convert the local normal into two height slopes. Integrate them by least squares, with penalties on differences between neighboring surfaces and on overall displacement. A discrete cosine transform solves this with free boundaries. Repeat five times and keep the surfaces ordered. This gives the **smooth stack**.

It lags behind sharp bends. Resample the cube along the smooth surfaces, where papyrus is nearly flat, and measure the slope that remains. The averaging window can now be long along the sheet (standard deviation 18 voxels) and short across it (4 voxels), so neighboring sheets do not blur into each other. Positions outside the cube carry no evidence and get zero weight. Integrate the correction, move the surfaces and repeat four times. This gives the **refined stack**.

Each stack has 79 ordered surfaces, three voxels apart on average. The refined stack follows creases more closely, the smooth one is steadier where layers are faint, and neither was best on every development panel. The detector uses both. No segmentation, surface network or fitted spiral is involved.

## 5. Detect strokes at several depths

Take every second surface of each stack: 40 smooth ones and 39 refined ones, offset by three voxels so that together they sample all 79 depths. For each surface, interpolate its height field and compute its local unit normals. Trilinearly sample 17 CT slices, from −8 to +8 native voxels along the reading direction. Reflect any out-of-range coordinates within the same crop. Clip to the first and 99th percentiles, center at the median and scale by 1.4826 times the median absolute deviation, estimated separately on a regular subset of each slab.

Feed each 17 × 256 × 256 tensor to one of two released networks. [Reader V3](https://huggingface.co/domenicor046/reader-v3) reads the smooth stack and [Reader V4](https://huggingface.co/domenicor046/reader-v4) reads the refined stack. They share one architecture. A local 3D stem pools depth features with attention and maxima, and a 2D residual encoder and decoder produce one score map for the slab. There is no fitting, test-time training or language model.

The fibers cannot tell up from down. Reader V3 therefore reads its surfaces as they are and Reader V4 after a 180° turn, so that one of the two always sees the text the right way up. Flipping a tangent axis as needed keeps handedness consistent with the face decision. The image transforms are undone before the maps are put in depth order.

## 6. Localize, reproject and combine

In the [prediction code](../ink/predict.py), let `s = clip((p − 0.24) / 0.66, 0, 1)` for the sigmoid response `p` of one stack. Let `m` be the maximum of `s` at the candidate surface and at the surfaces 12 voxels to either side. Missing neighbors count as zero. Use `s × (s + 0.09) / (m + 0.09)` to attenuate weaker responses. Strong responses at separated depths can both survive.

At each Cartesian output point use a monotone inverse lookup to find its fractional sheet index. Add one nominal voxel along the signed reading direction and trilinearly interpolate the field. This fixed offset accounts for the displacement between the response peak and labeled surface. Each stack is reprojected on its own, and the two results are then averaged at every voxel with their weights. A stroke that both networks place at the same position survives in full, whereas a response that only one of them sees is halved. If a crop was read from both faces, keep the larger of the two values. Return the central 208³ native-voxel support sampled at the selected output stride.

[The runner](../ink/stream.py) places independent crops on a 128-voxel grid. It downweights the crop margins, oblique corners and outermost reconstructed surfaces, then computes a weighted mean at every covered voxel. Scalar scores are stored as uint8 and weights as FP16 while blending. The runner can omit wholly uniform masked cubes. It performs no cross-crop filtering, tracking, calibration or orientation propagation.

## Umbilicus files

[umbilicus](../umbilicus) holds one file for each of the 13 evaluation scrolls. Seven are the official files. No official file existed for the other six, so [umbilicus.py](../ink/umbilicus.py) estimates one from the scan. It samples several hundred crops, takes the sheet axis and fiber cue of each as a vote for the side on which the center lies, and finds the smooth curve through the scan that agrees with most votes, by dynamic programming. The same command and settings work on any scroll:

```sh
python -m ink.umbilicus /data/scan.zarr centre.json
```

The detector treats both kinds of file alike. [TRAINING.md](TRAINING.md) states what the estimator's two small tables were learned from.

## Interpretation

The output is a 3D field of relative evidence for ink. **Preferred rendering** uses a mean slab centered on the recto with offsets −4, −2, 0, 2 and 4 native voxels, sampled trilinearly. This spans about 69–75 µm at the prize scan pitches. Compare with a nearby winding when available. The reconstructed surfaces are an internal sampling device. They need not coincide one-for-one with papyrus sheets.

The main failure modes are flaps folded back on themselves, sharp curvature within one crop, residual depth spread of the reader response and repeated texture mistaken for a stroke. A folded flap can turn both its written face and its lines, and then its fibers look exactly like those of an ordinary sheet. The detector catches it only if its score is weak. The method has no mechanism to fill missing text from linguistic context.
