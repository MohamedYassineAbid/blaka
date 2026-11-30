"""Train/val/test splits grouped by plate text (fixed seed).

Rules (docs/data_inspection.md):
- The same plate text (same car) never appears in two partitions.
- A detection image and its matched recognition crop share a partition (same text).
- Detection images without a text match can't be grouped, so they never go to test
  (they could be a test car photographed again); they are split train/val by image.
- The test partition is written once and must stay untouched until the final evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from src import data

SPLIT_FILE = config.SPLITS_DIR / "splits.csv"


def make_splits(seed: int = config.SEED, test_frac: float = config.TEST_FRACTION,
                val_frac: float = config.VAL_FRACTION, overwrite: bool = False) -> pd.DataFrame:
    """One row per image: source (det/rec), img_id, text (may be empty for det), split."""
    if SPLIT_FILE.exists() and not overwrite:
        raise FileExistsError(f"{SPLIT_FILE} exists; the test set must not change. Use load_splits().")
    rng = np.random.default_rng(seed)
    rec = data.load_recognition_labels()
    match = data.match_det_rec()

    texts = np.array(sorted(rec.text.unique()))
    rng.shuffle(texts)
    n_test = round(len(texts) * test_frac)
    n_val = round(len(texts) * val_frac)
    text_split = {t: "test" for t in texts[:n_test]}
    text_split.update({t: "val" for t in texts[n_test:n_test + n_val]})
    text_split.update({t: "train" for t in texts[n_test + n_val:]})

    rows = [{"source": "rec", "img_id": r.img_id, "text": r.text, "split": text_split[r.text]}
            for r in rec.itertuples()]
    unmatched = []
    for r in match.itertuples():
        if r.matched:
            rows.append({"source": "det", "img_id": r.det_id, "text": r.text, "split": text_split[r.text]})
        else:
            unmatched.append(r.det_id)
    unmatched = np.array(unmatched)
    rng.shuffle(unmatched)
    n_uval = round(len(unmatched) * val_frac / (1 - test_frac))
    rows += [{"source": "det", "img_id": i, "text": None, "split": "val" if k < n_uval else "train"}
             for k, i in enumerate(unmatched)]

    df = pd.DataFrame(rows)
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SPLIT_FILE, index=False)
    return df


def load_splits() -> pd.DataFrame:
    return pd.read_csv(SPLIT_FILE, dtype={"img_id": str, "text": str})


def ids(source: str, splits: tuple[str, ...], labelled_only: bool = False) -> list[str]:
    """Image ids for a source ('det'/'rec') in the given partitions."""
    df = load_splits()
    df = df[(df.source == source) & df.split.isin(splits)]
    if labelled_only:
        df = df[df.text.notna()]
    return df.img_id.tolist()


def assert_no_leak(df: pd.DataFrame | None = None) -> None:
    df = load_splits() if df is None else df
    by_text = df[df.text.notna()].groupby("text").split.nunique()
    assert (by_text == 1).all(), f"texts in several splits: {by_text[by_text > 1].index.tolist()[:5]}"
