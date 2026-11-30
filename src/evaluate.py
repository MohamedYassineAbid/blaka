"""Evaluation harness shared by all notebooks.

Any pipeline object works if:
  pipeline(img) -> {'plates': [{'box','conf','text'}], 'text': str, 't_total': float, ...}
  pipeline.read_text(crop) -> (label_str, details)   [for OCR-only evaluation]

Predictions are appended to a JSONL cache in outputs/<run_name>/ so long CPU runs can be
interrupted and resumed; metrics are computed from the cache.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

import config
from src import data, metrics


def _run(name: str, kind: str, ids: list[str], fn, limit: int | None, progress_every: int) -> list[dict]:
    path = config.OUTPUTS_DIR / name / f"{kind}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["img_id"]] = r
    todo = [i for i in ids if i not in done][: limit if limit is not None else None]
    t0 = time.perf_counter()
    with path.open("a", encoding="utf-8") as f:
        for k, img_id in enumerate(todo, 1):
            r = fn(img_id)
            r["img_id"] = img_id
            done[img_id] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if progress_every and k % progress_every == 0:
                el = time.perf_counter() - t0
                print(f"[{name}/{kind}] {k}/{len(todo)}  {el / k:.2f}s/img  ETA {(len(todo) - k) * el / k / 60:.1f} min")
    return [done[i] for i in ids if i in done]


def run_images(pipeline, name: str, ids: list[str], limit: int | None = None, progress_every: int = 20) -> pd.DataFrame:
    """Run the full pipeline on Zindi detection images (cached)."""
    def fn(img_id):
        out = pipeline(data.det_image(img_id))
        return {"text": out["text"], "t_total": out["t_total"],
                "t_detect": out.get("t_detect"), "t_ocr": out.get("t_ocr"),
                "plates": [{k: p[k] for k in ("box", "conf", "text") if k in p} for p in out["plates"]]}
    return pd.DataFrame(_run(name, "images", ids, fn, limit, progress_every))


def run_crops(pipeline, name: str, ids: list[str], limit: int | None = None, progress_every: int = 50) -> pd.DataFrame:
    """Run OCR only on Zindi recognition crops (cached)."""
    def fn(img_id):
        t0 = time.perf_counter()
        pred, details = pipeline.read_text(data.rec_image(img_id))
        return {"pred": pred, **details, "t_ocr": time.perf_counter() - t0}
    return pd.DataFrame(_run(name, "crops", ids, fn, limit, progress_every))


def score_images(df: pd.DataFrame) -> dict:
    """Detection metrics on all images, end-to-end text metrics on images with a text label."""
    det = data.load_detection_labels().set_index("img_id")
    gts = {i: det.loc[i, ["xmin", "ymin", "xmax", "ymax"]].tolist() for i in df.img_id}
    preds = dict(zip(df.img_id, df.plates))
    out = {f"det_{k}": v for k, v in metrics.detection_metrics(preds, gts).items()}
    from src import splits
    lab = splits.load_splits()
    lab = lab[lab.source == "det"].set_index("img_id").text
    e2e = df.assign(gt=df.img_id.map(lab)).dropna(subset=["gt"])
    out.update({f"e2e_{k}": v for k, v in metrics.text_metrics(e2e, "text", "gt").items()})
    out["sec_per_image"] = float(df.t_total.mean())
    return out


def score_crops(df: pd.DataFrame) -> dict:
    rec = data.load_recognition_labels().set_index("img_id").text
    d = df.assign(gt=df.img_id.map(rec))
    out = {f"ocr_{k}": v for k, v in metrics.text_metrics(d, "pred", "gt").items()}
    out["ocr_sec_per_crop"] = float(d.t_ocr.mean())
    return out


def append_result(row: dict, path: Path = config.DOCS_DIR / "results.csv") -> pd.DataFrame:
    """Insert or replace (by 'run') one experiment row in docs/results.csv."""
    df = results(path) if path.exists() else pd.DataFrame()
    row = {**row, "step": str(row.get("step", "")).zfill(2)}
    if "run" in df.columns and "run" in row:
        df = df[df.run != row["run"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)
    return df


def experiment(run: str, step: str, change: str, settings=None, images: list[str] | None = None,
               crops: list[str] | None = None, shared=None, eval_set: str = "dev", record: bool = True,
               progress_every: int = 0, ocr: bool = True):
    """Build a pipeline from `settings`, run it (cached under outputs/<run>/), score, record.

    Returns (row, pipeline). Pass `shared=` a previous pipeline to reuse its loaded models.
    """
    from src.pipeline import ALPRPipeline, Settings
    settings = settings or Settings()
    pipe = ALPRPipeline(settings, shared=shared, load_detectors=images is not None, load_ocr=ocr)
    out_dir = config.OUTPUTS_DIR / run
    out_dir.mkdir(parents=True, exist_ok=True)
    sj = out_dir / "settings.json"
    new = json.loads(json.dumps(settings.as_dict(), default=str))
    if sj.exists() and json.loads(sj.read_text(encoding="utf-8")) != new:
        raise ValueError(f"outputs/{run} was cached with different settings; delete that folder to re-run")
    sj.write_text(json.dumps(new, indent=1), encoding="utf-8")
    dev_file = out_dir / "device.txt"   # device the cached predictions (and timings) were produced on
    if not dev_file.exists():
        dev_file.write_text("cpu" if config.ON_CPU else "gpu")
    row = {"run": run, "step": step, "change": change, "eval_set": eval_set, "device": dev_file.read_text().strip()}
    if images is not None:
        sc = score_images(run_images(pipe, run, images, progress_every=progress_every))
        if not ocr:  # detection-only run: end-to-end text metrics are meaningless
            sc = {k: v for k, v in sc.items() if not k.startswith("e2e_")}
        row.update(sc)
    if crops is not None:
        row.update(score_crops(run_crops(pipe, run, crops, progress_every=progress_every)))
    if record:
        append_result(row)
    return row, pipe


def results(path: Path = config.DOCS_DIR / "results.csv") -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"step": str, "run": str})
    df["step"] = df.step.str.zfill(2)
    return df


# ---------------------------------------------------------------------------
# Hand-over of kept settings between notebooks + one-change-at-a-time selection
# ---------------------------------------------------------------------------
BEST_DIR = config.OUTPUTS_DIR / "best"


def save_settings(name: str, settings, score: float | None = None, run: str | None = None) -> None:
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    (BEST_DIR / f"{name}.json").write_text(json.dumps(
        {"settings": settings.as_dict(), "score": score, "run": run}, indent=1, default=str), encoding="utf-8")


def load_settings(name: str):
    """-> (Settings, score, run) saved by an earlier notebook."""
    from src.pipeline import Settings
    d = json.loads((BEST_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return Settings(**d["settings"]), d["score"], d["run"]


def choose(current, current_score: float, current_run: str, options: list, metric: str, **exp_kwargs):
    """Evaluate alternative changes on top of `current`; keep the best one only if it beats current.

    options: [(run, step, change, settings)]. Returns (settings, score, run, table).
    """
    table = []
    best = (current, current_score, current_run)
    for run, step, change, st in options:
        row, exp_kwargs["shared"] = experiment(run, step, change, st, **exp_kwargs)
        table.append(row)
        if row[metric] > best[1]:
            best = (st, row[metric], run)
    df = pd.DataFrame(table)
    if len(df):
        df["decision"] = ["KEEP" if r == best[2] else "revert" for r in df.run]
    return best[0], best[1], best[2], df
