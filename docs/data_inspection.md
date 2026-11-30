# Data inspection (step 0, 2026-11-30)

Numbers below were computed from the actual files (`src/data.py`, `notebooks/00_setup.ipynb`,
`notebooks/01_data_inspection.ipynb`). Raw data is local only and never committed.

## Sources
| Set | Content | Labels |
|---|---|---|
| Zindi detection | 900 full-car images `1.jpg`..`900.jpg` | `img_id,ymin,xmin,ymax,xmax` (px), 1 box/image |
| Zindi recognition | 900 plate crops, ids 0..910 (11 ids absent) | `img_id,text` |
| Roboflow "data science" v1 | 240 images (192 train / 25 valid / 23-25 test), stretched to 640x640 | YOLO, 1 class; images carry a Tayara.tn watermark |

The Zindi unlabeled test set (210 images) and sample submission were deleted: they cannot be scored.

## Plate text formats (Zindi recognition, n=900)
Charset: `0-9`, `T` (= تونس), `N` (= ن ت).

| Pattern | Count | Accepted by `config.PLATE_FORMATS` |
|---|---|---|
| 999T9999 | 545 | tunis |
| 99T9999 | 246 | tunis |
| 999T999 | 75 | tunis |
| 99T999 | 24 | tunis |
| 999T99 | 4 | tunis |
| 99T99 | 1 | tunis |
| 999999N | 5 | rs_nt |

Left group: 2-3 digits (24..195). Right group: 2-4 digits. The hypothesis "1-3 | تونس | 1-4"
holds for all `T` plates; the `N` series is a second format.

## Duplicates / leakage
- 217 plate texts occur more than once (521 of 900 crops; max 10x `106T2131`). Splits are
  therefore grouped by plate text so the same car never lands in train and test.
- Roboflow vs Zindi detection (dHash 256 bit): nearest-neighbour distance >= 68 for all 240
  Roboflow images (near-duplicates would be < 10); the 3 closest pairs were checked visually and
  are different cars. **No overlap**: the starting plate model (`Matricule_Yolov11m.pt`) never saw Zindi images, so Zindi is
  a valid cross-source test set for it.

## Plate boxes (Zindi detection)
Width 25-392 px (median 122), height 13-281 px (median 38.5).

## Detection images <-> recognition crops (end-to-end labels)
The two Zindi sets are the **same photos with shuffled ids** (same id never matches:
median dHash distance 125/256). Cropping each detection box and taking the nearest
recognition crop gives a bimodal distance: 691 pairs <= 60 bits, the rest 61-110.
16 pairs sampled across 16-106 bits were checked by eye: all <= 59 correct; above 60
mostly wrong. Threshold `config.MATCH_MAX_DIST = 60` -> **691 full images with a text
label** (`data.match_det_rec()`, run in `notebooks/00_setup.ipynb`). 8 recognition
crops are matched by two detection images (likely the same car photographed twice).

Consequence for splits: a recognition crop and its detection image must fall in the same
partition; splits are grouped by plate text, which guarantees this.
