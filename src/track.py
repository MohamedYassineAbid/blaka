"""Video extension - ByteTrack vehicle ids + per-track confidence-weighted plate voting.

For every processed frame:
  1. vehicles are tracked with ByteTrack (Ultralytics `model.track`, persist=True);
  2. the plate model runs inside each tracked vehicle box and the plate crop is buffered
     with its sharpness (variance of the Laplacian);
  3. every `ocr_every` processed frames, the SHARPEST buffered crop of each track is read
     (pipeline.read_text) and its valid text gets a vote weighted by plate_conf * ocr_conf.
The plate of a track is the text with the largest summed weight; its confidence is that
weight divided by the track's total weight. Output: annotated video + CSV.
"""
from __future__ import annotations

import csv
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import config
from src import enhance, postprocess, rectify


def sharpness(crop: np.ndarray) -> float:
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


class TrackVoter:
    def __init__(self):
        self.votes = defaultdict(lambda: defaultdict(float))
        self.frames = defaultdict(list)
        self.buffer = {}
        self.best = {}   # sharpest crop seen per track (saved for labelling / inspection)

    def offer(self, tid: int, crop: np.ndarray, plate_conf: float):
        s = sharpness(crop)
        if tid not in self.buffer or s > self.buffer[tid][0]:
            self.buffer[tid] = (s, crop, plate_conf)
        if tid not in self.best or s > self.best[tid][0]:
            self.best[tid] = (s, crop)

    def flush(self, read_text):
        for tid, (_, crop, pconf) in self.buffer.items():
            text, info = read_text(crop)
            if text:
                self.votes[tid][text] += pconf * max(info.get("ocr_conf", 0.0), 1e-3)
        self.buffer.clear()

    def result(self, tid: int) -> tuple[str, float, float]:
        v = self.votes.get(tid)
        if not v:
            return "", 0.0, 0.0
        text, w = max(v.items(), key=lambda kv: kv[1])
        return text, w / sum(v.values()), sum(v.values())


def process_video(pipe, video_path, out_dir=None, frame_step: int = config.VIDEO_FRAME_STEP,
                  ocr_every: int = config.VIDEO_OCR_EVERY, write_video: bool = True, max_frames: int | None = None):
    """Run tracking + voting on one video. Returns (rows, stats); writes <stem>.mp4/.csv in out_dir."""
    video_path = Path(video_path)
    out_dir = Path(out_dir or config.OUTPUTS_DIR / "video")
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if write_video:
        writer = cv2.VideoWriter(str(out_dir / f"{video_path.stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / frame_step, (w, h))
    vd = pipe.vehicles
    vd.model.predictor = None  # fresh tracker state per video
    voter = TrackVoter()
    seen = defaultdict(list)
    idx = processed = 0
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and idx >= max_frames):
            break
        idx += 1
        if (idx - 1) % frame_step:
            continue
        processed += 1
        img = enhance.enhance(frame, pipe.s.enhance)
        res = vd.model.track(img, persist=True, tracker="bytetrack.yaml", classes=vd.classes, conf=vd.conf,
                             imgsz=vd.imgsz, device=vd.device, verbose=False)[0]
        boxes = []
        if res.boxes.id is not None:
            for b, tid in zip(res.boxes, res.boxes.id.int().tolist()):
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                x1, y1 = max(0, x1), max(0, y1)
                boxes.append((tid, [x1, y1, x2, y2]))
                seen[tid].append(idx)
                if x2 - x1 < 20 or y2 - y1 < 20:
                    continue
                plates = pipe.plates(img[y1:y2, x1:x2], offset=(x1, y1))
                if plates:
                    p = max(plates, key=lambda d: d["conf"])
                    px1, py1, px2, py2 = rectify.pad_box(p["box"], img.shape, pipe.s.crop_pad)
                    voter.offer(tid, img[py1:py2, px1:px2].copy(), p["conf"])
        if processed % ocr_every == 0:
            voter.flush(pipe.read_text)
        if writer is not None:
            for tid, (x1, y1, x2, y2) in boxes:
                text, conf, _ = voter.result(tid)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 128, 0), 2)
                label = f"#{tid} {postprocess.ascii_display(text)}" + (f" {conf:.0%}" if text else "")
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (255, 128, 0), -1)
                cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(frame)
    voter.flush(pipe.read_text)
    cap.release()
    if writer is not None:
        writer.release()
    crop_dir = out_dir / "crops"
    crop_dir.mkdir(exist_ok=True)
    for tid, (_, crop) in voter.best.items():
        cv2.imwrite(str(crop_dir / f"{video_path.stem}_track{tid:03d}.png"), crop)
    rows = []
    for tid, frames in sorted(seen.items()):
        text, conf, weight = voter.result(tid)
        rows.append({"video": video_path.name, "track_id": tid, "plate": text,
                     "display": postprocess.display(text) if text else "", "confidence": round(conf, 3),
                     "vote_weight": round(weight, 3), "first_frame": frames[0], "last_frame": frames[-1],
                     "frames": len(frames)})
    with open(out_dir / f"{video_path.stem}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["video", "track_id", "plate"])
        wr.writeheader()
        wr.writerows(rows)
    el = time.perf_counter() - t0
    return rows, {"video": video_path.name, "frames_read": idx, "frames_processed": processed,
                  "sec": el, "fps_processed": processed / el if el else 0.0}


def video_accuracy(rows: list[dict], labels: list[str]) -> dict:
    """Per-vehicle plate accuracy against the plates visible in the video (manual labels)."""
    found = {r["plate"] for r in rows if r["plate"]}
    hit = sum(lbl in found for lbl in labels)
    named = [r for r in rows if r["plate"]]
    correct = sum(r["plate"] in labels for r in named)
    return {"labelled_vehicles": len(labels), "recognised": hit,
            "per_vehicle_accuracy": hit / len(labels) if labels else float("nan"),
            "tracks_with_plate": len(named), "track_precision": correct / len(named) if named else float("nan")}
