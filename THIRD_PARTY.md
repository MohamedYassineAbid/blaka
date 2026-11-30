# Third-party code, models and data

## Code
| Component | Source | License |
|---|---|---|
| Repository this project started from (plate model, test videos) | [fedei10/Car-Detection](https://github.com/fedei10/Car-Detection), Copyright (c) 2024 fedi belakhal | MIT (see `LICENSE`) |
| Ultralytics YOLO11, ByteTrack integration | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| EasyOCR | [JaidedAI/EasyOCR](https://github.com/JaidedAI/EasyOCR) | Apache-2.0 |
| PyTorch / torchvision | [pytorch/pytorch](https://github.com/pytorch/pytorch) | BSD-3-Clause |
| OpenCV | [opencv/opencv](https://github.com/opencv/opencv) | Apache-2.0 |
| NumPy, pandas, Pillow | numpy / pandas-dev / python-pillow | BSD-3-Clause / BSD-3-Clause / MIT-CMU (HPND) |
| lap (ByteTrack assignment) | gatagat/lap | BSD-2-Clause |

> Note: Ultralytics is AGPL-3.0. Using it in this project is fine for coursework;
> distributing a combined work requires complying with AGPL terms.

## Models
| Model | Source | License / notes |
|---|---|---|
| `models/Matricule_Yolov11m.pt` | From fedei10/Car-Detection: `yolo11m.pt`, 50 epochs, batch 16, imgsz 640, on the Roboflow set below (192 train / 24 val) | MIT (repo) + Ultralytics AGPL-3.0 weights lineage |
| `yolo11n/s/m.pt` (COCO vehicles; final: yolo11m) | Ultralytics release assets, trained on COCO | AGPL-3.0 |
| `models/plate_zindi_ft.pt` | Fine-tuned here from `Matricule_Yolov11m.pt` on Zindi train | Trained on Zindi data; committed |
| `models/crnn_plate.pt` | CRNN trained here on Zindi plate crops (`src/crnn.py`) | Trained on Zindi data; committed |
| EasyOCR `english_g2`, `arabic` recognizers, CRAFT detector (compared in notebooks 02-04, 07) | JaidedAI EasyOCR model hub | Apache-2.0 |

## Datasets
| Dataset | Used for | License / terms |
|---|---|---|
| Roboflow "data science" v1 (fedi-qhzfy/data-science-eif4x), 240 images | Training set of `Matricule_Yolov11m.pt`; cross-source test | MIT (stated in export README); images carry a Tayara.tn watermark, so the photo rights are unclear |
| Zindi Tunisian license plates (detection 900 + recognition 900; the 210 unlabeled test images were not used) | Splits, plate-detector fine-tuning, CRNN training, all evaluation | Publicly available on Zindi; raw files committed in `dataset/`, splits in `data/splits/` |

The other datasets listed in the brief (UA-DETRAC, Stanford Cars, KITTI, OpenALPR, Kaggle Tunisian
Licensed Plates, SSIG, AOLP, CCPD, SLPD, EMNIST/SynthText) were **not used**: COCO-pretrained vehicles,
the Roboflow + Zindi plates and the Zindi crops were enough (test end-to-end exact match 0.81), and
synthetic plates were not needed (CRNN 5-fold CV exact 0.86).
