# Scroll centers

One JSON file per evaluation scroll, giving the center of the scroll on each z-slice in native voxels of the original volume listed in [volumes.json](../docs/volumes.json). The format is that of the public umbilicus files. The detector uses only `x`, `y` and `z` of the control points and interpolates linearly between them.

## Official files

Unmodified copies from the Vesuvius Challenge open data bucket. Annotated by the challenge team. The original data terms apply.

| Scroll | Source | SHA-256 starts with |
|---|---|---|
| PHerc. 125 | [20250821151825-umbilicus-20260808111524.json](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/representations/umbilicus/20250821151825-umbilicus-20260808111524.json) | `51093ffdcb28f6ba` |
| PHerc. 211 | [20250821151803-umbilicus-20260808112626.json](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/representations/umbilicus/20250821151803-umbilicus-20260808112626.json) | `b6da51b5e37a68aa` |
| PHerc. 358 | [20250821151737-umbilicus-20260922235631.json](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/representations/umbilicus/20250821151737-umbilicus-20260922235631.json) | `35da77bc3ffd0055` |
| PHerc. 800 | [20250521135224-umbilicus-20260924033751.json](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0800/representations/umbilicus/20250521135224-umbilicus-20260924033751.json) | `b23e1b009ad91552` |
| PHerc. 813 | [20250821151723-umbilicus-20260924033203.json](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0813/representations/umbilicus/20250821151723-umbilicus-20260924033203.json) | `aef3351569472bf4` |
| PHerc. 826 | [20250821151701-umbilicus-20260808113303.json](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0826/representations/umbilicus/20250821151701-umbilicus-20260808113303.json) | `fc9c54cdc0ea7f0e` |
| PHerc. 1203 | [20250820131727-umbilicus-20260924035533.json](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1203/representations/umbilicus/20250820131727-umbilicus-20260924035533.json) | `03a6797e4b2d99dd` |

## Estimated files

No official file was available for these six scrolls on December 29, 2026. They were made from the CT alone with `python -m ink.umbilicus` and its default settings, the same for all six. Nobody edited the result, and the `metadata` field marks them with `"estimated": true`. The last column is the share of fiber votes that point toward the final curve.

| Scroll | Crops used | Agreement |
|---|---|---|
| PHerc. 191 | 733 | 87% |
| PHerc. 257 | 756 | 84% |
| PHerc. 268 | 652 | 69% |
| PHerc. 1218 | 716 | 87% |
| PHerc. 1447 | 688 | 93% |
| PHerc. 1545 | 708 | 87% |

PHerc. 268 is the least certain. Its fibers give a weak signal and the top of the scan is a broken fragment, so the curve there is an extrapolation.

An official file, once one exists, can replace an estimated one without any other change. [METHOD.md](../docs/METHOD.md#umbilicus-files) describes the estimator and [centres.py](../validation/centres.py) tests it on the seven scrolls with an official file.
