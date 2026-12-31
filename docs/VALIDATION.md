# Evaluation

The detector sees only a CT cube and the direction to the scroll center. Separate programs score its finished 3D output against public surfaces, readings and labels. None of the scrolls in the five panels below was used to train either network, so those results are a transfer to unseen scrolls.

**What these scores do not show.** None of them counts the consecutive letters a papyrologist can read. They do not establish the prize's target of legible text in five reserved regions. Three later sections show [letters in a reserved region](#letters-in-a-reserved-region) and [ink that is visible in the CT](#ink-that-shows-in-the-ct), and say [what our search did not find](#search-for-text-in-the-reserved-regions).

## Results

Every panel ran with the same code, weights and settings. Scores use the mean of five samples from −4 to +4 voxels along the surface normal, the suggested judging render.

| Panel | Crops | Compared with | Score |
|---|---:|---|---:|
| PHerc. 211, below the reserved region | 324 | Surface readings by Reader V4, Reader V3, Argus V3 (correlation) | 0.887, 0.888, 0.856 |
| PHerc. 306 B | 399 | Surface readings by Reader V4, Reader V3, Argus V3 (correlation) | 0.899, 0.915, 0.858 |
| PHerc. 358, Site B | 619 | Published Reader V3 reading (correlation) | 0.834 |
| The reserved part of Site B alone | | Published Reader V3 reading (correlation) | 0.856 |
| PHerc. 841 | 63 | Public ink labels (AUROC, 95% bootstrap interval) | 0.810 [0.769, 0.853] |
| PHerc. 1447, below the reserved region | 1,184 | Public ink annotations on two windings (AUROC) | 0.853, 0.789 |

- **PHerc. 211 and 306 B.** The surface readings come from Reader V4, Reader V3 and Argus V3 on a surface traced by other means. The first two are the networks inside this detector, and [Argus V3](https://huggingface.co/ruiconte/argus-v3) was fine-tuned from Reader V3. Agreement with them shows how much of their signal the volume method recovers without being given the surface. It is not an independent transcription.
- **PHerc. 358.** The published reading was also made with Reader V3. That network reaches about 0.93 against the published image when we run it on the published surface, which is the practical ceiling here.
- **PHerc. 841.** The labels were transferred from a scan at a higher resolution and can be displaced. On the same points the three surface readings score 0.816 (Reader V4), 0.818 (Reader V3) and 0.828 (Argus V3). The bootstrap interval of each difference from the detector includes zero. These scores are averages over CT blocks. With all points pooled the detector scores 0.769, and the three readings 0.781, 0.778 and 0.784.
- **PHerc. 1447.** The [annotations by Youssef Nader](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) cover windings 58 and 60. His published base model never saw this scroll. Its predictions on the traced surfaces score 0.862 and 0.810 on the same points. The dataset page reports 0.845 and 0.803 for a version fine-tuned on the neighboring windings. The Argus V3 model card reports 0.856 and 0.776 for Reader V3, and 0.860 and 0.791 for Argus V3. All of these models read the given surfaces. The published figures come from other scoring code, so compare them only roughly.
- **Telling neighboring sheets apart.** These two windings run about 25 voxels apart. At 5,555 places only one of the two is annotated as ink. The detector gives that one the higher score in 81% of cases, averaged over the two directions (95% interval 73% to 89%). The published base model, which was given each surface, does so in 83%.
- PHerc. 306 B and 841 have no umbilicus file here. Their faces were chosen from the fibers alone.

All five panels were in view during development. They guided the choice of settings, and no weight was fit to them. Read the scores as development results, not as a blind test.

## Known text

![Public reading and this detector on PHerc. 306 B](pherc306b.png)

The scored window on PHerc. 306 B holds a line of text, and the line is legible in the 3D output. The upper image is the public Reader V3 reading on a traced surface. The lower image samples this detector's output at the same positions, without smoothing across the page. Each image is stretched to its own gray range. This scroll is not one of the 13 evaluation scrolls.

![Published prediction, this detector and the published annotation on PHerc. 1447](pherc1447.png)

PHerc. 1447 is one of them. This window on winding 58 lies at about z 13,300 to 14,400, below the reserved region, which starts at z 16,198. The top image is the published base-model prediction on the traced surface, the middle one is this detector's 3D output at the same positions, and the bottom one is the published annotation. The detector was not given the surface. Several letters of the annotated line can be made out in its output. Others are fragments.

## Site B, a partly reserved surface

![Published reading and this detector on PHerc. 358](siteb.png)

Site B on PHerc. 358 is a public surface with text that reaches into a reserved region. It covers z 9,311 to 10,937, and everything from z 9,830 on is reserved. The upper image is the published Reader V3 reading by the [Greek Library Team](https://github.com/l-pommeret/PHerc0358-first-letters), on a surface they traced. The lower image samples this detector's 3D output at the same positions. The detector was not given the surface. Each image is stretched to its own gray range.

The letter at the far left of the upper line lies on a folded flap. On more than half of its area the written face looks away from the center. The detector recovers most of it because it reads crops with a weak face score from both faces.

## What the second network and the second face add

The first version of this detector ran Reader V4 alone on one stack of smooth surfaces, and chose the face from the fibers. We compared it with the submitted version on a random sample of crops from each panel. The table gives the mean score per crop, and the mean paired change with its standard error. For this test the first version was told the correct face, whereas the submitted version had to find it. The comparisons with the first version were made with development scripts and an earlier package, which are not part of this release.

| Panel | Crops | Score | First version | Submitted | Change |
|---|---:|---|---:|---:|---:|
| PHerc. 358 | 64 | published reading | 0.535 | 0.678 | +0.143 ± 0.038 |
| PHerc. 1447 | 40 | labels, AUROC | 0.713 | 0.771 | +0.058 ± 0.022 |
| PHerc. 841 | 40 | labels, AUROC | 0.771 | 0.780 | +0.009 ± 0.021 |
| PHerc. 211 | 40 | Reader V4 | 0.874 | 0.864 | −0.009 ± 0.018 |
| | | Reader V3 | 0.798 | 0.879 | +0.080 ± 0.020 |
| | | Argus V3 | 0.758 | 0.849 | +0.091 ± 0.019 |
| PHerc. 306 B | 40 | Reader V4 | 0.853 | 0.834 | −0.019 ± 0.015 |
| | | Reader V3 | 0.792 | 0.837 | +0.044 ± 0.015 |
| | | Argus V3 | 0.738 | 0.804 | +0.066 ± 0.014 |

Only PHerc. 1447 and 841 are compared with labels instead of a reader's output. The gain is clear on PHerc. 1447, and there is none on PHerc. 841. The larger gains against Reader V3 and Argus V3 and on PHerc. 358 are partly built in: the submitted version adds Reader V3, Argus V3 was fine-tuned from it, and the reference on PHerc. 358 is a Reader V3 reading. Agreement with Reader V4 drops slightly, as expected when it is no longer the only network. On PHerc. 211 the strokes look fuller and the background cleaner than in the first version, but some thin strokes lose sharpness.

In 13 of the 64 crops on PHerc. 358 the sign of the face score is wrong. All of them lie on or next to the folded flap. Nine have a weak score, so they are also read from the correct face. The other four are lost.

## Known false alarms

A [public set of audited marks](https://github.com/mg255/vesuvius-inclusion-test/tree/060a0c862ee39d737c989199e405fbd30bcb7365/dataset) lists 50 places where Reader V3 reports ink and the authors judged that there is none, mostly at cracks or on plain papyrus. It also has 18 marks on published text. The labels are one team's judgment, and the two kinds come mostly from different scrolls. Four of the marks on text are on PHerc. 343, which shares its inventory number with PHerc. 343 P in the training data of both networks. The scans are different.

| | First version | Submitted | Public Reader V3 on a traced surface |
|---|---:|---:|---:|
| False marks that still stand out from their surroundings (AUROC of at least 0.7) | 28 of 50 | 31 of 50 | 50 of 50 |
| Marks on text that stand out in the same way | 14 of 18 | 16 of 18 | 18 of 18 |
| AUROC of the peak score, marks on text against false marks | 0.746 | 0.799 | 0.914 |

**The detector repeats most of these false alarms.** Check a bright mark along a crack or a gap against the CT before reading it as ink. Adding Reader V3 did not make this clearly worse. The public surface reading shows every false mark, because the set was collected from it. Its peak score still separates text from false marks better than this detector's does.

## Letters in a reserved region

![CT, this detector and a direct surface reading on two sheets of PHerc. 1447](pherc1447-reserved.png)

This place on PHerc. 1447 lies at z 16,913 to 18,392. The reserved region starts at z 16,198. We found it with the search described in the next section, and did not change the detector afterwards. The columns show two neighboring sheets of papyrus.

- **Top:** the CT on the sheet. Black patches are places where the surface is torn.
- **Middle:** this detector's 3D output at the same positions, with the suggested judging render. It ran on all 659 crops around this place, on the grid and with the settings of the volume runner. It was not given the surface.
- **Bottom:** Argus V3 reading the surface directly. This network is not part of the detector, but it was fine-tuned from Reader V3, which is.

Left of the tear the two surfaces coincide, so the phi appears on both. We cannot tell which of the two sheets it belongs to.

| Shape | Sheet | A point on the stroke (z, y, x) | Detector score there |
|---|---|---|---:|
| T with a foot | 1, upper line | 17452, 4363, 2509 | 0.94 |
| second upright, joined to the T by the top bar | 1, upper line | 17426, 4206, 2849 | 0.73 |
| phi, of which the detector shows the stem and the lower half of the ring | left of the tear | 17821, 5025, 2523 | 0.88 |
| zigzag, like a zeta | 1, lower line | 18157, 4625, 2306 | 0.80 |
| fork, like an upsilon | 1, lower line | 18173, 4291, 2741 | 0.75 |
| long diagonal | 2 | 17831, 4356, 2419 | 0.92 |
| large round letter | 2 | 17752, 4173, 2699 | 0.88 |

**This is not yet a text.** It is about five letters on two lines of sheet 1, and one or two on sheet 2. The prize asks for ten in a row. We name shapes only and leave the reading to papyrologists.

**What supports the letters.** Their size and spacing fit the text on other windings. The T is 4.0 mm tall, and the tops of the two lines on sheet 1 are 6.2 mm apart. In the published annotations on windings 58 and 60 most letters are 3.4 to 4.6 mm tall, and the tops of neighboring lines are 5.6 to 6.8 mm apart. The networks see tiles of 2.2 mm, so they cannot know the line spacing. The curved strokes cross the fibers in both directions. Four overlapping traces with different starting points show the same shapes.

**What stays open.** No unrelated network has confirmed the letters. Argus V3 marks the same strokes, and its reading correlates with the detector at 0.81 on both sheets, but it could share the mistakes of Reader V3. The ink cannot be seen in the CT itself, unlike in the example from PHerc. 358 below. The same holds for the annotated ink on winding 58, so it decides nothing here. The stem of the T runs along a rough strip between two bundles of vertical fibers, and one arm of the fork lies in a gap between fibers. A single stroke of that kind could be a false alarm. The gray patches on the right third of sheet 1 lie on rough papyrus and are no letters. We started the two surfaces by eye at strokes that the detector had marked, and then followed the edge between papyrus and air in the CT.

The [README](../README.md#see-a-letter-in-a-reserved-region) gives the commands that reproduce the T from the public scan. The surfaces are stored in [p1447-sheets.npz](../validation/p1447-sheets.npz).

## Ink that shows in the CT

![Crackle in the CT of PHerc. 358 and the outline of this detector's output](pherc358-crackle.png)

These three places lie in the reserved region of PHerc. 358. The top row is the unprocessed CT on the papyrus surface. The bottom row shows the same views with the outline where this detector's score passes 0.5. The bar is 0.5 mm. Each outline encloses a network of fine cracks. Dried ink often shows this crackle, and it led to the first letters found inside a closed scroll in 2023. It can be checked in the scan without any network.

| Stroke | A point on it (z, y, x) | Detector score there |
|---|---|---:|
| upright | 12517, 4675, 3020 | 0.96 |
| short stroke | 12524, 5356, 2748 | 0.81 |
| hook | 12457, 5160, 2742 | 0.95 |

To check for a chance match we tested the whole window around them, 8 by 11 mm at seven depths. We measured how dense the CT is with dark lines that run diagonally to the papyrus fibers. They are denser where the detector reports ink (AUROC 0.63). None of 400 randomly shifted copies of the detector output reached that value. The highest came to 0.61. On PHerc. 1447 the same test gives no clear signal, neither at the letters above nor at the annotated ink on winding 58.

The strokes on PHerc. 358 do not add up to readable letters. Cracks can also raise the score where there is no ink, as the section on [false alarms](#known-false-alarms) shows, so these places still need an expert's eye.

## Search for text in the reserved regions

We looked for text with a scouting tool that is not part of the package. It traced 30 patches of papyrus inside the reserved regions of ten scrolls: PHerc. 125, 211, 257, 268, 358, 800, 813, 826, 1203 and 1447. Some patches started at random points, others at the strongest strokes that both networks had reported. Each measures 1,024 to 2,304 voxels down the page and 1,536 to 3,200 along the lines. Together they cover about 44 cm², counting overlaps once. Reader V3 and V4 then read every patch at 11 or 17 depths. A trace that drifts off its sheet breaks letters into fragments. In 19 of the patches we therefore followed the sheets through the CT afterwards and looked at the readings along them. That completed the letters on PHerc. 1447 but added no new ones.

PHerc. 1447 gave the letters and PHerc. 358 the crackle shown above. Most other patches show isolated strokes, some of them as wide as a pen stroke. **We found no line of ten letters in any reserved region.** This says little about the regions as a whole, since each holds thousands of square centimeters of papyrus by our rough estimate. PHerc. 191, 1218 and 1545 were not searched.

## How the scores are computed

[Validation input](../validation/input.py) downloads the raw 128³ CT chunks that the listed crops need and checks their hashes. [Prediction](../validation/predict.py) calls the same detector function as the volume runner on the same kind of 256³ cube, and stores the score field with its blending weights. The list of coordinates only schedules crops. It never supplies features, geometry or a parameter value. Reference images, meshes and labels are fetched afterwards, by the scoring programs. These apply the overlap average of the volume runner, check that every contributing crop is present, and sample the resulting uint8 field trilinearly.

| Panel | Source | Scope |
|---|---|---|
| p211 | [PHerc. 211](https://scrollprize.org/data_browser/PHerc0211) | 1,600 × 1,024 native surface pixels in the lower two thirds of the scan |
| p306 | [PHerc. 306 B](https://scrollprize.org/data_browser/PHerc0306B) | 2,264 × 800 native surface pixels at 8.64 µm |
| p358 | [PHerc. 358, Site B](https://github.com/l-pommeret/PHerc0358-first-letters) | 2,800 × 1,240 native surface pixels, 76% of the scored points inside the reserved region |
| p841 | [PHerc. 841](https://scrollprize.org/data_browser/PHerc0841) | 63 CT cubes with public supervision masks from three segments, projected from 2.403 µm onto 9.366 µm CT |
| p1447 | [PHerc. 1447, windings 58 and 60](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) | 443,226 annotated surface points in the lower two thirds of the scan |
| hard | [Hard negatives for 9 µm ink models](https://huggingface.co/datasets/john6383/vesuvius-hard-negatives) | 68 marks in 67 crops from PHerc. 211, 306 B, 343, 841, 846 A and 846 B |

- **Crop placement.** For PHerc. 211 and 306 B the crops sit on the grid of the volume runner. For PHerc. 358, 841 and 1447 and for the audited marks the grid is shifted by 64 voxels, half a step, on every axis. Crops then line up with the stored CT chunks, which saves downloads. The size, spacing and overlap rule of the crops are the same. As a check we repeated all of Site B on the runner's own grid, with a development script. It scores 0.846, and 0.864 in the reserved part, slightly above the table. We also ran `infer.py` itself from the public archive on two letters in the reserved region. Its output is the same as in that repeated run, up to rounding.
- **Surface panels.** For PHerc. 211 and 306 B, [render.py](../validation/render.py) computes the Pearson correlation with each public eightfold-downsampled image. The projection is sampled every two voxels and smoothed with a Gaussian of three native voxels, normalized by the valid area. The valid mask is eroded by two output pixels. For PHerc. 358, [siteb.py](../validation/siteb.py) computes the correlation over all valid mesh vertices without smoothing.
- **Label panels.** For PHerc. 841, [annotations.py](../validation/annotations.py) samples up to 600 positive and 600 negative points in each 128³ block with a fixed seed. The score is the AUROC averaged over blocks, with 5,000 bootstrap draws over axial groups of blocks. Spatial dependence can extend between groups. For PHerc. 1447, [windings.py](../validation/windings.py) computes the AUROC over all annotated vertices.
- **Selection.** The windows on PHerc. 211 and 306 B were chosen where a public reading shows strokes. The windows on PHerc. 841 follow from label coverage. None was chosen by looking at this detector's output. The selection favors visible ink and mixed regions, so the scores say nothing about false positives over a whole scroll.

## Reproduce

From the repository root, choose a folder for the data and one for the results. Each panel runs independently, can be interrupted and resumed, and needs network access for the public data. All of them together need about 12 GiB of CT.

```sh
python -m pip install -r validation/requirements.txt
for panel in p211 p306 p358 p841 p1447 hard; do
  python -m validation.input $panel cache
  python -m validation.predict $panel cache results
done
python -m validation.render p211 cache results
python -m validation.render p306 cache results
python -m validation.siteb cache results
python -m validation.annotations cache results --compare-images
python -m validation.windings cache results
python -m validation.hard cache results
python -m validation.report results review.html
```

`python -m validation.smoke cache results` runs the detector on one fixed cube inside the reserved region of each of the 13 evaluation scans and checks for finite output. All 13 pass. It says nothing about text. `python -m validation.centres` repeats the test of the umbilicus estimator. With each scroll held out in turn, 3.8% of the crops lie on the wrong side of the estimated center, and 3.4% in the highest third.

On an Apple M5 Pro, three crops computed on the CPU in FP32 and on the GPU in FP16 differ by at most 0.0024 on a scale from 0 to 1. CUDA remains untested.

## Credits

The public reference images and CT data are credited to the Vesuvius Challenge and its contributors, including Domenico Russo for Reader V3 and V4, Youssef Nader for the annotations on PHerc. 1447, Rui Conte for Argus V3, the Greek Library Team for the surface and reading on PHerc. 358, and the authors of vesuvius-inclusion-test for the audited marks. Source locations and checksums are in the JSON manifests under [validation](../validation). The original data and any displays derived from them, including the five figures above and the two stored surfaces, remain under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
