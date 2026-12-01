<div align="center">

# Lawha · لوحة
### Tunisian licence plate recognition for photos, video and live streams

![Python](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLO11-Ultralytics-111F68)
![FastAPI](https://img.shields.io/badge/web%20demo-FastAPI-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

**81.1 % end-to-end exact match** on an untouched test split · **0.037 s / image** on a GTX 1650 · trained weights included

<img src="docs/images/video_annotated.jpg" alt="A phone video of a Tunisian street annotated by Lawha: cars in blue boxes with track ids and plate readings, plates in green boxes" width="820">

</div>

---

Lawha finds Tunisian licence plates and reads them in full, including the Arabic word in the middle. It handles both national formats:

| Format | Example | Label in code |
|---|---|---|
| Series · تونس · number | `124 تونس 4938` | `124T4938` |
| Number · ن ت | `103679 ن ت` | `103679N` |

It started as a university computer-vision project. Every design decision is backed by a measured experiment, and the
trained models are committed, so you can run it straight after installing, without training anything.

## Contents
- [Results](#results)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Web platform](#web-platform)
- [Data](#data)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Credits and licences](#credits-and-licences)

## Results

Measured once, at the end, on the **untouched test split**: 106 full photos and 136 plate crops. No plate in the test split appears in training
or validation (notebook `10`).

| Metric | First run (v1) | Lawha |
|---|---:|---:|
| Plate detection AP50 | 0.963 | **0.990** |
| OCR exact match on plate crops | 4.4 % | **84.6 %** |
| OCR character error rate | 90.6 % | **6.0 %** |
| **End-to-end exact match** (photo → full plate text) | 8.5 % | **81.1 %** |
| Seconds per photo, GPU (GTX 1650) | 0.099 | **0.037** |
| Seconds per photo, CPU | 0.672 | **0.246** |

- **Reader:** CRNN 5-fold cross-validation reaches 86 % ± 6 % exact match and 3.6 % CER. The best EasyOCR setup reached 31.1 % on validation crops, against 82.6 % for the CRNN.
- **Video:** 8 of the 10 labelled cars are read correctly across the 8 phone test videos (`docs/video_labels.csv`).
- **Scoring:** a “no answer” counts as wrong, and an answer is only correct if every digit and the format match.

All 40 runs, including the changes we dropped, are logged in [`docs/results.md`](docs/results.md) and `docs/results.csv`.

## How it works

```mermaid
flowchart LR
    A[Photo or video frame] --> B{Video?}
    B -- yes --> C[Car detector<br/>YOLO11m · COCO<br/>+ ByteTrack ids]
    B -- no --> D
    C --> D[Plate detector<br/>YOLO11m fine-tuned<br/>on Zindi]
    D --> E[Tight crop<br/>no padding]
    E --> F[CRNN + CTC reader<br/>alphabet 0-9 T N]
    F --> G{Valid Tunisian format<br/>and confidence ≥ 0.8?}
    G -- yes --> H[124T4938<br/>124 تونس 4938]
    G -- no --> I[No answer]
```

| Stage | Module | Final choice and the evidence for it |
|---|---|---|
| 1. Enhancement | `src/enhance.py` | None: CLAHE, gamma and denoising gave no detection gain (nb 05) |
| 2. Cars | `src/vehicles.py` | YOLO11m, cars only (AP50 0.899 → 0.921). Used only for video tracking; skipping it on single photos keeps the same AP50 and is 2.6× faster (nb 05) |
| 3. Plates | `src/plates.py` | YOLO11m plate model fine-tuned on the Zindi training photos: mAP50 on Zindi val 0.934 → 0.991 (nb 06) |
| 4. Crop | `src/rectify.py` | No padding: end-to-end 70.1 % → 80.4 % on val with the CRNN (nb 08) |
| 5. Reading | `src/crnn.py`, `src/ocr.py` | CRNN + CTC trained on 1,120 Tunisian plate crops (nb 07) |
| 6. Validation | `src/postprocess.py` | Accepts only `config.PLATE_FORMATS`; gives no answer below 0.8 reader confidence (nb 08) |
| Video | `src/track.py` | ByteTrack ids; every 5 frames, the sharpest crop of each car is read; readings are voted, weighted by detector × reader confidence (nb 09) |

<details>
<summary><b>The reader (CRNN)</b></summary>

- **Input:** a grayscale crop resized to 32 × 128.
- **CNN:** 6 conv blocks (32 → 192 channels).
- **Sequence model:** the CNN output becomes 32 columns × 384 features, read by a 2-layer bidirectional LSTM (128 units each way).
- **Output:** 13 symbols per column, `0-9`, `T` (تونس), `N` (ن ت) and the CTC blank, decoded greedily.
- **Confidence:** the mean probability of the emitted characters.
- **Training data:** 632 Zindi crops plus 488 plate boxes cut from the matched Zindi photos.
- **Augmentation:** border jitter, ±5° rotation, shear, brightness, blur, noise and low-resolution simulation.
- **Optimisation:** AdamW, one-cycle LR 1e-3, batch 32, 60 epochs, best validation epoch kept.
</details>

<details>
<summary><b>The plate detector</b></summary>

The starting model `Matricule_Yolov11m.pt` (yolo11m trained on 240 Roboflow photos) had never seen a Zindi image, so
Zindi gave a fair cross-source test. We fine-tuned it on 660 Zindi training photos: 640 px, batch 8, first 10 layers
frozen to fit a 4 GB GPU, up to 30 epochs with early stopping (patience 10). It stopped after 28 epochs, about 45 min.

| mAP50 | Zindi val | Roboflow test |
|---|---:|---:|
| Starting model | 0.934 | 1.000 |
| Fine-tuned | **0.991** | 0.966 |
</details>

## Quick start

```bash
git clone https://github.com/MohamedYassineAbid/plates-detection.git && cd plates-detection
python3 -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate

# PyTorch: pick ONE
pip install torch==2.15.0+cpu   torchvision==0.29.2+cpu   --index-url https://download.pytorch.org/whl/cpu
pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132

pip install -r requirements.txt
```

Read a plate from a photo or a video:

```bash
python scripts/demo.py path/to/car.jpg      # prints the plate, writes outputs/demo/car.jpg
python scripts/demo.py path/to/video.mp4    # writes outputs/demo/video.mp4 (annotated) and video.csv
```

The GPU is used automatically when one is available. Set `ALPR_DEVICE=cpu` to force the CPU, or `ALPR_DEVICE=0` to pick the first GPU.

Use it from Python:

```python
import cv2
from src.pipeline import ALPRPipeline

pipe = ALPRPipeline()                       # loads the committed weights
result = pipe(cv2.imread("car.jpg"))
print(result["text"], result["display"])    # 124T4938  124 تونس 4938
```

## Web platform

<img src="docs/images/web_demo.jpg" alt="The Lawha web platform processing a phone video, with the plate list on the right" width="820">

```bash
python -m app.server                    # http://localhost:8000
python -m app.server --host 0.0.0.0     # reachable from a phone on the same Wi-Fi
```

- **Upload a video:** watch it being processed live, then play the annotated result in the page and download the plates as CSV.
- **Live streams:** paste a YouTube live link, an HLS `.m3u8`, an `rtsp://` or HTTP MJPEG URL, or type `0` for the webcam.
- **Phone as a camera:** use an IP-camera app such as *IP Webcam* on Android and paste its URL, for example `http://192.168.1.20:8080/video`.
- **Sample clips:** run any video from `testvideos/` with one click.

Live streams always process the newest frame, so the delay never grows. Expect about 13–15 fps on a GTX 1650. One
job runs at a time, and results are saved in `outputs/web/<job id>/`. YouTube links and in-browser playback of the
annotated video need `ffmpeg` (`sudo apt install ffmpeg`).

## Data

| Source | Content | Used for |
|---|---|---|
| Zindi, Tunisian licence plates (detection) | 900 car photos, one plate box each | Plate detector fine-tuning, end-to-end evaluation |
| Zindi, Tunisian licence plates (recognition) | 900 plate crops with their text | CRNN training and evaluation |
| Roboflow “data science” v1 (`fedi-qhzfy/data-science-eif4x`) | 240 photos, MIT | Trained the starting plate model |
| [fedei10/Car-Detection](https://github.com/fedei10/Car-Detection) | `Matricule_Yolov11m.pt` + 8 phone videos | Starting plate model, video test |
| COCO, via Ultralytics | `yolo11m.pt` | Car detector, used as is |

The raw files are in `dataset/` and the frozen split is in `data/splits/splits.csv`. Details are in [`docs/data_inspection.md`](docs/data_inspection.md):

- **Linking photos to text.** The two Zindi sets are the same photos with shuffled ids. Each labelled box is cut from its photo and matched to the closest recognition crop by a 256-bit perceptual hash (dHash). A match must be at most 60 bits apart; 16 pairs checked by eye set that threshold. This gives **691** photos with a known plate text.
- **Splits by plate, not by photo.** 217 plate texts appear more than once (up to 10 times), so the 596 distinct plates are shuffled with seed 42 and split 70 / 15 / 15. A photo and its crop always share a split. The 209 photos without a match only go to train or validation. The split file is written once, and the code refuses to overwrite it.

| Split | Photos | Crops |
|---|---:|---:|
| train | 660 | 632 |
| validation | 134 | 132 |
| test | 106 | 136 |

## Reproducing the experiments

The project is eleven notebooks, run in order. Each answers one question and keeps or reverts one change. `config.py`
always describes the best pipeline measured so far.

| Notebook | Question | Outcome |
|---|---|---|
| `00_setup` | Link photos to text, freeze the splits | 691 labelled photos |
| `01_data_inspection` | Formats, duplicates, overlap between sources | 7 formats, 217 repeated plates, no Roboflow/Zindi overlap |
| `02_first_run` | Baseline v1 | 6.5 % end to end (dev) |
| `03_ocr_easyocr` | EasyOCR settings, digit-group rule | OCR exact 7.6 % → 30.5 % |
| `04_preprocessing` | 9 crop recipes | 2× upscale + gray best (34.0 %) |
| `05_vehicle_stage` | Padding, vehicle stage, enhancement | Cars only; vehicle stage skipped on photos |
| `06_plate_detector` | Cross-source test, fine-tuning | AP50 0.922 → 0.988 (val) |
| `07_ocr_crnn` | EasyOCR vs a trained CRNN | 31.1 % → 82.6 % (val crops) |
| `08_postprocessing` | Padding with the CRNN, confidence threshold | 0 % padding, min confidence 0.8 |
| `09_video` | Tracking and voting | 8 of 10 labelled cars |
| `10_final_evaluation` | The test split, opened once | 81.1 % end to end |

```bash
for nb in notebooks/*.ipynb; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"
done
```

Each run is cached in `outputs/<run>/`; delete a folder to recompute it. Because the weights are committed, notebooks
06 and 07 skip training; delete `models/plate_zindi_ft.pt` or `models/crnn_plate.pt` to retrain. A full run takes about
1.5 h on a GTX 1650.

Before committing, run `nbstripout --install --attributes .gitattributes` once so notebook outputs are stripped.

## Repository layout

```
├── config.py            # every setting of the final pipeline, with the notebook that justifies it
├── src/
│   ├── pipeline.py      # photo → plates → text
│   ├── track.py         # video: ByteTrack ids + per-car voting (FrameTracker)
│   ├── vehicles.py  plates.py  enhance.py  rectify.py
│   ├── ocr.py  crnn.py  postprocess.py
│   └── data.py  splits.py  evaluate.py  metrics.py
├── notebooks/           # 00–10, committed without outputs
├── scripts/demo.py      # command-line demo
├── app/                 # web platform (FastAPI server + static page)
├── models/              # trained and base weights (no training needed)
├── dataset/             # raw Zindi and Roboflow files
├── data/splits/         # frozen train / val / test split
├── testvideos/          # 8 phone videos
├── docs/                # results log, data inspection, video labels, report (report/main.pdf)
└── outputs/             # cached experiment runs
```

| Weights | What it is |
|---|---|
| `models/plate_zindi_ft.pt` | Plate detector used by the pipeline |
| `models/crnn_plate.pt` | CRNN plate reader |
| `models/yolo11m.pt` | COCO car detector (video tracking) |
| `models/Matricule_Yolov11m.pt` | Starting plate detector, before fine-tuning |

## Limitations

- **Tunisian plates only.** Other countries' plates are detected and boxed, but not read.
- **Two-line plates** are not supported, because the reader expects a single line. They are a common source of “no answer”.
- **Typical errors:** a dropped or extra digit, and logos or badges next to the number read as digits (see the error analysis in notebook 10).
- **Small video evaluation.** It rests on 10 labelled cars.
- **Distance.** Wide traffic cameras are usually too far away to read a plate.

## Credits and licences

- **Starting point:** [fedei10/Car-Detection](https://github.com/fedei10/Car-Detection), © 2024 fedi belakhal, MIT (see [`LICENSE`](LICENSE)). It provided the starting plate model and the test videos.
- **Data:** Zindi Tunisian licence plate datasets (detection and recognition), and Roboflow “data science” v1 (MIT; its images carry a Tayara.tn watermark).
- **Libraries and models:**
  - [Ultralytics YOLO11 and ByteTrack](https://github.com/ultralytics/ultralytics), AGPL-3.0. Distributing a combined work requires complying with AGPL terms.
  - [EasyOCR](https://github.com/JaidedAI/EasyOCR), Apache-2.0. Used as a baseline.
  - [PyTorch](https://github.com/pytorch/pytorch), BSD-3-Clause.
  - [OpenCV](https://github.com/opencv/opencv), Apache-2.0.
  - [FastAPI](https://github.com/fastapi/fastapi), MIT.
  - [yt-dlp](https://github.com/yt-dlp/yt-dlp), Unlicense.

A full project report is available at [`docs/report/main.pdf`](docs/report/main.pdf).
