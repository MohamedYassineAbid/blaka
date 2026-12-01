"""Web demo: Tunisian plate recognition on uploaded videos and live streams.

    python -m app.server                 -> http://localhost:8000
    python -m app.server --port 9000 --host 0.0.0.0

Sources: an uploaded video, one of the sample videos in testvideos/, or a live URL:
YouTube live link, HLS (.m3u8), RTSP, HTTP MJPEG (e.g. a phone running an IP-camera app)
or a webcam index such as 0. One job runs at a time (the GPU and the tracker are shared);
starting a new one stops the current one. Results go to outputs/web/<job id>/.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src import postprocess, track  # noqa: E402

WEB_DIR = config.OUTPUTS_DIR / "web"
STATIC_DIR = Path(__file__).parent / "static"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
PREVIEW_MAX_W = 1280
FINAL = {"done", "stopped", "error"}


# --------------------------------------------------------------------------- model
class Engine:
    """Loads the pipeline once in the background so the page is usable immediately."""

    def __init__(self):
        self.pipe = None
        self.error = ""
        self.ready = threading.Event()
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from src.pipeline import ALPRPipeline
            self.pipe = ALPRPipeline()
        except Exception as e:  # shown in the page instead of crashing the server
            self.error = f"{type(e).__name__}: {e}"
        self.ready.set()

    def state(self) -> dict:
        if not self.ready.is_set():
            return {"status": "loading", "device": config.DEVICE}
        if self.error:
            return {"status": "error", "error": self.error, "device": config.DEVICE}
        return {"status": "ready", "device": "cpu" if config.DEVICE == "cpu" else "gpu"}


def plate_parts(text: str) -> dict:
    """'117T3989' -> {'kind': 'tn', 'left': '117', 'right': '3989'}; '103679N' -> {'kind': 'nt', 'num': ...}."""
    if text.endswith("N"):
        return {"kind": "nt", "num": text[:-1]}
    left, _, right = text.partition("T")
    return {"kind": "tn", "left": left, "right": right}


# --------------------------------------------------------------------------- jobs
class Job:
    def __init__(self, kind: str, source, label: str):
        self.id = uuid.uuid4().hex[:10]
        self.kind, self.source, self.label = kind, source, label   # kind: 'file' | 'live'
        self.dir = WEB_DIR / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.status, self.error, self.note = "starting", "", ""
        self.progress: float | None = None
        self.fps = 0.0
        self.processed = 0
        self.t_start = time.time()
        self.stop_flag = threading.Event()
        self.cond = threading.Condition()
        self.jpeg: bytes | None = None
        self.seq = 0
        self.plates: list[dict] = []        # snapshot, rebuilt by the worker after each frame
        self.crops: dict[int, bytes] = {}   # tid -> jpeg of the sharpest plate crop
        self._crop_sharp: dict[int, float] = {}
        self.video_file: Path | None = None
        self.playable = False   # True when the annotated video is H.264 (plays in the browser)
        self.csv_file: Path | None = None
        self.thread: threading.Thread | None = None

    # called from the worker thread only
    def publish(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        if w > PREVIEW_MAX_W:
            frame = cv2.resize(frame, (PREVIEW_MAX_W, int(h * PREVIEW_MAX_W / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.cond:
                self.jpeg, self.seq = buf.tobytes(), self.seq + 1
                self.cond.notify_all()

    def snapshot(self, ft: track.FrameTracker):
        out = []
        for tid, votes in list(ft.voter.votes.items()):
            text, conf, weight = ft.voter.result(tid)
            if not text:
                continue
            best = ft.voter.best.get(tid)
            if best and best[0] != self._crop_sharp.get(tid):
                ok, buf = cv2.imencode(".jpg", best[1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    self.crops[tid], self._crop_sharp[tid] = buf.tobytes(), best[0]
            first_t, last_t = ft.times.get(tid, [0.0, 0.0])
            out.append({"track_id": tid, "plate": text, "display": postprocess.display(text),
                        "ascii": postprocess.ascii_display(text), **plate_parts(text),
                        "confidence": round(conf, 3), "votes": len(votes), "weight": round(weight, 3),
                        "frames": len(ft.seen.get(tid, [])), "first_t": round(first_t, 2),
                        "last_t": round(last_t, 2), "has_crop": tid in self.crops})
        merged: dict[str, dict] = {}
        for r in sorted(out, key=lambda r: -r["weight"]):
            m = merged.get(r["plate"])
            if m is None:
                merged[r["plate"]] = {**r, "track_ids": [r["track_id"]]}
                continue
            m["track_ids"].append(r["track_id"])
            m["frames"] += r["frames"]
            m["first_t"], m["last_t"] = min(m["first_t"], r["first_t"]), max(m["last_t"], r["last_t"])
            m["confidence"] = max(m["confidence"], r["confidence"])
        self.plates = sorted(merged.values(), key=lambda r: -r["last_t"])

    def finalize(self, ft: track.FrameTracker | None):
        if ft is None:
            return
        ft.finish()
        self.snapshot(ft)
        rows = ft.rows(self.label)
        for r in rows:
            first_t, last_t = ft.times.get(r["track_id"], [None, None])
            r["first_seen_s"], r["last_seen_s"] = first_t, last_t
        self.csv_file = self.dir / "plates.csv"
        track.write_rows_csv(rows, self.csv_file)

    def state(self) -> dict:
        return {"id": self.id, "kind": self.kind, "label": self.label, "status": self.status,
                "error": self.error, "note": self.note, "progress": self.progress, "fps": round(self.fps, 1),
                "processed": self.processed, "elapsed": round(time.time() - self.t_start, 1),
                "plates": self.plates, "has_video": bool(self.video_file and self.video_file.exists()
                                                         and self.status in FINAL), "playable": self.playable,
                "has_csv": bool(self.csv_file and self.csv_file.exists())}


def _ema(old: float, dt: float) -> float:
    inst = 1.0 / dt if dt > 0 else 0.0
    return inst if old == 0 else 0.85 * old + 0.15 * inst


def run_file(job: Job, pipe):
    """Process a video file frame by frame (same settings as scripts/demo.py), preview + webm output."""
    ft = None
    try:
        cap = cv2.VideoCapture(str(job.source))
        if not cap.isOpened():
            raise RuntimeError("cannot open the video file")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        step = config.VIDEO_FRAME_STEP if fps > 40 else 1   # tuned on 60 fps phone videos
        raw = job.dir / "annotated_raw.mp4"   # mp4v is ~6 ms/frame (VP8 was 83); made browser-playable at the end
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (w, h))
        ft = track.FrameTracker(pipe)
        job.status, job.progress = "running", 0.0
        idx, last = 0, time.perf_counter()
        while not job.stop_flag.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if (idx - 1) % step:
                continue
            boxes, plate_boxes = ft.step(frame, idx, t=idx / fps)
            ft.draw(frame, boxes, plate_boxes)
            writer.write(frame)
            job.publish(frame)
            job.snapshot(ft)
            now = time.perf_counter()
            job.fps, last = _ema(job.fps, now - last), now
            job.processed = ft.processed
            job.progress = min(1.0, idx / total) if total else None
        cap.release()
        writer.release()
        stopped = job.stop_flag.is_set()
        job.status = "finalizing"
        job.finalize(ft)
        job.video_file, job.playable = to_browser_video(raw, job.dir / "annotated.mp4")
        job.status = "stopped" if stopped else "done"
        if job.status == "done":
            job.progress = 1.0
    except Exception as e:
        job.error, job.status = f"{type(e).__name__}: {e}", "error"
        try:
            job.finalize(ft)
        except Exception:
            pass


def to_browser_video(src: Path, dst: Path) -> tuple[Path, bool]:
    """Re-encode to H.264 with ffmpeg so browsers can play it; keep the mp4v file if that fails."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)],
                           capture_output=True)
        if r.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            src.unlink(missing_ok=True)
            return dst, True
    return src, False


def resolve_source(url: str):
    """Turn what the user typed into (source, label, ffmpeg options or None).

    YouTube links are resolved with yt-dlp; their stream URLs need the request headers yt-dlp
    returns, which OpenCV cannot send, so they are decoded by an ffmpeg subprocess instead.
    """
    url = url.strip()
    if re.fullmatch(r"\d{1,2}", url):
        return int(url), f"Webcam {url}", None
    if re.search(r"(^|\.|//)(youtube\.com|youtu\.be)/", url):
        import yt_dlp
        opts = {"quiet": True, "no_warnings": True, "noplaylist": True,
                "format": "bestvideo[height<=720][vcodec^=avc1]/bestvideo[height<=720]/best[height<=720]/best"}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        if not shutil.which("ffmpeg"):
            raise RuntimeError("YouTube links need ffmpeg installed (sudo apt install ffmpeg)")
        ff = {"headers": info.get("http_headers") or {}, "w": info.get("width") or 1280,
              "h": info.get("height") or 720, "realtime": not info.get("is_live")}
        title = info.get("title") or url
        return info["url"], (f"{title} (live)" if info.get("is_live") else title), ff
    return url, url, None


class LatestFrame:
    """Reads a live source in its own thread and keeps only the newest frame (no growing lag)."""

    def __init__(self, src, stop: threading.Event, ff: dict | None = None):
        self.src, self.stop, self.ff = src, stop, ff
        self.frame, self.seq, self.failed = None, 0, False
        self.cond = threading.Condition()
        self.cap = self.proc = None
        if ff:
            self._open_ffmpeg()
        else:
            self.cap = cv2.VideoCapture(src)
            if not self.cap.isOpened():
                raise RuntimeError("cannot open the stream (check the URL / camera)")
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        threading.Thread(target=self._read, daemon=True).start()

    def _open_ffmpeg(self):
        ff = self.ff
        headers = "".join(f"{k}: {v}\r\n" for k, v in ff["headers"].items())
        cmd = ["ffmpeg", "-loglevel", "error", "-nostdin"]
        if ff["realtime"]:
            cmd.append("-re")            # recorded video: read at playback speed, like a live feed
        cmd += ["-headers", headers, "-i", self.src, "-an", "-vf", f"scale={ff['w']}:{ff['h']}",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10 ** 7)

    def _grab(self):
        if self.proc is None:
            return self.cap.read()
        w, h = self.ff["w"], self.ff["h"]
        buf = self.proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            return False, None
        return True, np.frombuffer(buf, np.uint8).reshape(h, w, 3)

    def _read(self):
        misses = 0
        while not self.stop.is_set():
            ok, frame = self._grab()
            if not ok:
                misses += 1
                if self.proc is not None or misses > 8:
                    break
                if misses > 3:          # OpenCV sources: try to reconnect a few times before giving up
                    self.cap.release()
                    time.sleep(1.0)
                    self.cap = cv2.VideoCapture(self.src)
                continue
            misses = 0
            with self.cond:
                self.frame, self.seq = frame, self.seq + 1
                self.cond.notify_all()
        with self.cond:
            self.failed = True
            self.cond.notify_all()
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
        else:
            self.cap.release()

    def close(self):
        """Unblock and end the reader (a stalled ffmpeg pipe would otherwise block forever)."""
        self.stop.set()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()

    def next(self, after: int, timeout: float = 10.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > after or self.failed or self.stop.is_set(), timeout)
            if self.seq > after:
                return self.frame, self.seq
            return None, after


def run_live(job: Job, pipe, url: str):
    ft = reader = None
    try:
        job.status = "connecting"
        src, label, ff = resolve_source(url)
        job.label = label
        reader = LatestFrame(src, job.stop_flag, ff)
        ft = track.FrameTracker(pipe)
        job.status = "running"
        seq, idx, last = 0, 0, time.perf_counter()
        while not job.stop_flag.is_set():
            frame, seq = reader.next(seq)
            if frame is None:
                if job.stop_flag.is_set():
                    break
                if reader.failed:
                    if idx == 0:
                        raise RuntimeError("the stream sent no frames (check the URL / camera)")
                    job.note = "The stream ended or stopped sending frames."
                    break
                continue
            frame = frame.copy()
            idx += 1
            boxes, plate_boxes = ft.step(frame, idx, t=time.time() - job.t_start)
            ft.draw(frame, boxes, plate_boxes)
            job.publish(frame)
            job.snapshot(ft)
            now = time.perf_counter()
            job.fps, last = _ema(job.fps, now - last), now
            job.processed = ft.processed
        job.finalize(ft)
        job.status = "stopped"
    except Exception as e:
        job.error, job.status = f"{type(e).__name__}: {e}", "error"
        try:
            job.finalize(ft)
        except Exception:
            pass
    finally:
        job.stop_flag.set()   # also stops the reader thread
        if reader is not None:
            reader.close()


# --------------------------------------------------------------------------- app
engine = Engine()
app = FastAPI(title="ALPR Tunisia demo")
_current: Job | None = None
_jobs: dict[str, Job] = {}
_lock = threading.Lock()


def _start(job: Job, target, *args) -> Job:
    global _current
    if not engine.ready.is_set():
        raise HTTPException(503, "the models are still loading, try again in a few seconds")
    if engine.error:
        raise HTTPException(500, f"model failed to load: {engine.error}")
    with _lock:
        if _current and _current.thread and _current.thread.is_alive():
            _current.stop_flag.set()
            _current.thread.join(timeout=15)
        _current = job
        _jobs[job.id] = job
        job.thread = threading.Thread(target=target, args=(job, engine.pipe, *args), daemon=True)
        job.thread.start()
    return job


def _job(jid: str) -> Job:
    job = _jobs.get(jid)
    if job is None:
        raise HTTPException(404, "unknown job")
    return job


class LiveRequest(BaseModel):
    url: str


class SampleRequest(BaseModel):
    name: str


def _samples() -> list[str]:
    return sorted(p.name for p in config.VIDEO_DIR.glob("*") if p.suffix.lower() in VIDEO_EXT)


@app.get("/api/state")
def state():
    return {"engine": engine.state(), "job": _current.state() if _current else None, "samples": _samples()}


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"unsupported file type '{ext}' (use {', '.join(sorted(VIDEO_EXT))})")
    job = Job("file", None, Path(file.filename).name)
    dst = job.dir / f"input{ext}"
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)
    job.source = dst
    return _start(job, run_file).state()


@app.post("/api/sample")
def sample(req: SampleRequest):
    if req.name not in _samples():
        raise HTTPException(404, "unknown sample video")
    return _start(Job("file", config.VIDEO_DIR / req.name, req.name), run_file).state()


@app.post("/api/live")
def live(req: LiveRequest):
    if not req.url.strip():
        raise HTTPException(400, "enter a stream URL or a webcam number")
    return _start(Job("live", None, req.url.strip()), run_live, req.url).state()


@app.post("/api/stop")
def stop():
    if _current:
        _current.stop_flag.set()
    return {"ok": True}


@app.get("/api/stream/{jid}.mjpg")
def stream(jid: str):
    job = _job(jid)

    def frames():
        seq = 0
        while True:
            with job.cond:
                job.cond.wait_for(lambda: job.seq > seq or job.status in FINAL, timeout=2.0)
                jpeg, new_seq = job.jpeg, job.seq
            if new_seq > seq and jpeg:
                seq = new_seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + \
                      b"\r\n\r\n" + jpeg + b"\r\n"
            elif job.status in FINAL:
                return

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/api/frame/{jid}.jpg")
def frame(jid: str):
    job = _job(jid)
    if not job.jpeg:
        raise HTTPException(404, "no frame yet")
    return Response(job.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/crop/{jid}/{tid}.jpg")
def crop(jid: str, tid: int):
    data = _job(jid).crops.get(tid)
    if data is None:
        raise HTTPException(404, "no crop")
    return Response(data, media_type="image/jpeg")


@app.get("/api/video/{jid}.mp4")
def video(jid: str):
    job = _job(jid)
    if not (job.video_file and job.video_file.exists() and job.status in FINAL):
        raise HTTPException(404, "video not ready")
    return FileResponse(job.video_file, media_type="video/mp4", filename=f"{Path(job.label).stem}_plates.mp4")


@app.get("/api/csv/{jid}.csv")
def csv_file(jid: str):
    job = _job(jid)
    if not (job.csv_file and job.csv_file.exists()):
        raise HTTPException(404, "csv not ready")
    return FileResponse(job.csv_file, media_type="text/csv", filename=f"{Path(job.label).stem}_plates.csv")


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


def main():
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to open it from other devices on the network")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    print(f"ALPR demo on http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
