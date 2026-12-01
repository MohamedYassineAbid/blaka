# Tunisian License Plate Recognition (ALPR)

University computer-vision project: detect and read Tunisian license plates (`117 تونس 3989`, `103679 ن ت`)
in images and videos. Third-party code, models and data are credited in `THIRD_PARTY.md`.

## Pipeline (final settings in `config.py`)
| Stage | Module | Final choice (evidence) |
|---|---|---|
| 1. Enhancement | `src/enhance.py` | none: CLAHE / gamma / denoise gave no detection gain (nb05) |
| 2. Vehicles | `src/vehicles.py` | yolo11m, cars only; used for video tracking. On single images it is skipped: same plate AP50, 2.6x faster (nb05) |
| 3. Plates | `src/plates.py` | YOLO11m plate model fine-tuned on Zindi train (nb06) |
| 4. Crop preprocessing | `src/rectify.py` | none for the CRNN (it normalises itself); best for EasyOCR was 2x upscale + grayscale (nb04) |
| 5. OCR | `src/ocr.py`, `src/crnn.py` | CRNN+CTC trained on plate crops, alphabet `0-9 T N` (nb07) |
| 6. Validation | `src/postprocess.py` | formats from `config.PLATE_FORMATS`; no answer if CRNN confidence < 0.8 (nb08) |
| Video | `src/track.py` | ByteTrack ids, sharpest crop read every 5 processed frames, confidence-weighted vote (nb09) |

## Results
Untouched **test split** (106 full images, 136 plate crops; no plate shared with train/val), notebook 10:

| | v1 (first run) | Final |
|---|---|---|
| Plate detection AP50 | 0.963 | **0.990** |
| OCR exact match on plate crops | 0.044 | **0.846** |
| OCR character error rate | 0.906 | **0.060** |
| End-to-end exact match (full image -> plate text) | 0.085 | **0.811** |
| Seconds / image, GPU (GTX 1650) | 0.099 | **0.037** |
| Seconds / image, CPU | 0.672 | **0.246** |

CRNN 5-fold cross-validation on dev: exact 0.86 ± 0.06, CER 0.036. Video: 8 of 10 labelled vehicles read correctly
in the 8 test videos (`docs/video_labels.csv`). Every change, kept or reverted, is a row in `docs/results.md`.

## Install
```bash
python3 -m venv .venv && source .venv/bin/activate            # Windows: .venv\Scripts\activate
# torch: pick one (see requirements.txt)
pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
#   or GPU: pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
nbstripout --install --attributes .gitattributes              # strips notebook outputs on commit
```
The Zindi files are already in `dataset/` (`license_plates_detection_train.{zip,csv}`, `license_plates_recognition_train.{zip,csv}`)
and the trained weights in `models/`, so `scripts/demo.py` works right after install, with no training. The GPU is used automatically when available; `ALPR_DEVICE=cpu` forces the CPU.

## Reproduce everything
Run the notebooks in order (VS Code: kernel `.venv`; or headless):
```bash
for nb in notebooks/*.ipynb; do jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"; done
```
`00` setup, `01` data inspection, `02` first run (v1), `03` EasyOCR settings, `04` crop preprocessing ablation,
`05` vehicle stage / padding / enhancement, `06` plate detector fine-tuning + cross-source test, `07` CRNN + CV,
`08` low-confidence fallback, `09` video, `10` final test evaluation + error analysis.
Each run is cached in `outputs/<run>/`; delete a folder to recompute it. Notebooks 06 and 07 create the trained
weights `models/plate_zindi_ft.pt` and `models/crnn_plate.pt`, which the final pipeline needs. Both are committed,
so those notebooks skip training (delete a weight file to retrain it). Approximate time on a GTX 1650: ~1.5 h (plate fine-tuning ~50 min).

## Web demo (upload, live streams, phone camera)
```bash
python -m app.server                     # then open http://localhost:8000
python -m app.server --host 0.0.0.0      # also reachable from other devices on the network
```
- **Upload video**: drop a file. It is processed with live preview; then the annotated video plays in the page and the plates can be downloaded as CSV.
- **Live stream**: paste a YouTube live link, an HLS `.m3u8`, `rtsp://` or HTTP MJPEG URL, or type `0` for the webcam.
  For a phone camera, install an IP-camera app (e.g. "IP Webcam" on Android) and paste its URL, e.g. `http://192.168.1.20:8080/video`.
- **Sample clips**: one click on any video in `testvideos/`.

Each car gets a ByteTrack id; its plate is the weighted vote of the sharpest crops (same code as `scripts/demo.py`).
One job runs at a time; results are saved in `outputs/web/<job id>/`. Install `ffmpeg` (`sudo apt install ffmpeg`)
for YouTube links and for playing the annotated video in the browser. The model reads Tunisian plates only.

## Run on your own image or video
```bash
python scripts/demo.py path/to/car.jpg       # prints the plate, writes outputs/demo/car.jpg
python scripts/demo.py path/to/video.mp4     # writes outputs/demo/video.mp4 (annotated) and video.csv
```

## Layout
| Path | Content |
|---|---|
| `config.py` | Paths, device, final pipeline settings (with the evidence for each), plate formats |
| `src/` | All logic; notebooks and `scripts/demo.py` only call it |
| `notebooks/` | `00`-`10`: data, experiments, training, evaluation (committed without outputs) |
| `docs/` | `data_inspection.md`, `results.md` / `results.csv` (every experiment), `video_labels.csv` |
| `models/Matricule_Yolov11m.pt` | Starting plate detector (see `THIRD_PARTY.md`) |
| `testvideos/` | Sample videos |

## Data rules
Zindi data, `data/`, `yolo_data/`, `outputs/`, zips and trained weights are gitignored and must never be shared.
Secrets go in `.env` (gitignored) and are read via `os.environ`.
