"""Run the full ALPR pipeline on an image or a video with the best settings from config.py.

  python scripts/demo.py path/to/image.jpg            -> prints plates, writes outputs/demo/<name>.jpg
  python scripts/demo.py path/to/video.mp4            -> writes outputs/demo/<name>.mp4 and <name>.csv
  ALPR_DEVICE=0 python scripts/demo.py ...            -> use the first CUDA GPU
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def main() -> None:
    import cv2

    import config
    from src import postprocess, track
    from src.pipeline import ALPRPipeline

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="image or video file")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS_DIR / "demo")
    args = ap.parse_args()
    if not args.source.exists():
        sys.exit(f"not found: {args.source}")
    args.out.mkdir(parents=True, exist_ok=True)
    pipe = ALPRPipeline()

    if args.source.suffix.lower() in VIDEO_EXT:
        rows, stats = track.process_video(pipe, args.source, args.out)
        for r in rows:
            if r["plate"]:
                print(f"track {r['track_id']:3d}  {r['display']:20s}  conf {r['confidence']:.2f}  frames {r['frames']}")
        print(f"{stats['frames_processed']} frames in {stats['sec']:.0f}s -> {args.out / args.source.stem}.mp4/.csv")
        return

    img = cv2.imread(str(args.source))
    if img is None:
        sys.exit(f"cannot read image: {args.source}")
    res = pipe(img)
    for k, p in enumerate(res["plates"]):
        x1, y1, x2, y2 = p["box"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if k == 0 and res["text"]:
            cv2.putText(img, postprocess.ascii_display(res["text"]), (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    out = args.out / f"{args.source.stem}.jpg"
    cv2.imwrite(str(out), img)
    print(f"plate: {res['display'] or '(none read)'}  [{res['text']}]  {res['t_total']:.2f}s  -> {out}")


if __name__ == "__main__":
    main()
