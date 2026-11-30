"""Stage 5 (trained engine) - small CRNN + CTC plate recognizer trained on labelled crops.

Alphabet: digits + 'T' (the word تونس as one token) + 'N' (ن ت), so the output is directly
in label format ('117T3989'). Input: grayscale crop resized to 32x128.

Training data for a split = Zindi recognition crops of that split + the plate boxes cut
from the matched detection images of the same split (same photos, different framing).
Splits are grouped by plate text, so no car is shared between train and val/test.
Weights trained on Zindi data stay local (models/*.pt is gitignored).
"""
from __future__ import annotations

import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

import config
from src import data, splits

ALPHABET = "0123456789TN"
H, W = 32, 128


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class CRNN(nn.Module):
    def __init__(self, n_classes: int = len(ALPHABET) + 1, hidden: int = 128):
        super().__init__()

        def blk(i, o, pool):
            layers = [nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
            if pool:
                layers.append(nn.MaxPool2d(pool))
            return layers
        self.cnn = nn.Sequential(*blk(1, 32, (2, 2)), *blk(32, 64, (2, 2)), *blk(64, 128, None),
                                 *blk(128, 128, (2, 1)), *blk(128, 192, None), *blk(192, 192, (2, 1)),
                                 nn.Dropout2d(0.1))
        self.rnn = nn.LSTM(192 * 2, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):                      # x: (B,1,32,128)
        f = self.cnn(x)                        # (B,192,2,32)
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)
        return self.fc(self.rnn(f)[0])         # (B,32,classes)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def to_input(crop: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA if g.shape[1] > W else cv2.INTER_CUBIC)
    return (g.astype(np.float32) / 255.0 - 0.5) / 0.5


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Geometric + photometric augmentation on a BGR crop (training only)."""
    h, w = img.shape[:2]
    # random crop/pad of the borders (detector boxes are never exact)
    dx1, dx2 = (int(w * rng.uniform(-0.06, 0.06)) for _ in range(2))
    dy1, dy2 = (int(h * rng.uniform(-0.12, 0.12)) for _ in range(2))
    img = cv2.copyMakeBorder(img, max(0, -dy1), max(0, -dy2), max(0, -dx1), max(0, -dx2), cv2.BORDER_REPLICATE)
    img = img[max(0, dy1):img.shape[0] - max(0, dy2), max(0, dx1):img.shape[1] - max(0, dx2)]
    h, w = img.shape[:2]
    # rotation / shear
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-5, 5), 1.0)
    M[0, 1] += rng.uniform(-0.15, 0.15)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    # photometric
    img = img.astype(np.float32) * rng.uniform(0.6, 1.4) + rng.uniform(-40, 40)
    if rng.random() < 0.3:
        img = 255 - img if rng.random() < 0.3 else img
    if rng.random() < 0.3:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.3:
        img = img + np.random.normal(0, rng.uniform(3, 12), img.shape)
    if rng.random() < 0.3:  # simulate low resolution
        f = rng.uniform(0.4, 0.8)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f), (w, h))
    return np.clip(img, 0, 255).astype(np.uint8)


def load_samples(parts: tuple[str, ...], include_det: bool = True) -> list[tuple[np.ndarray, str]]:
    """(BGR crop, text) for recognition crops (+ matched detection crops) of the given splits."""
    sp = splits.load_splits()
    sp = sp[sp.split.isin(parts) & sp.text.notna()]
    out = [(data.rec_image(r.img_id), r.text) for r in sp[sp.source == "rec"].itertuples()]
    if include_det:
        det = data.load_detection_labels().set_index("img_id")
        for r in sp[sp.source == "det"].itertuples():
            b = det.loc[r.img_id]
            out.append((data.det_image(r.img_id)[b.ymin:b.ymax, b.xmin:b.xmax], r.text))
    return out


def encode(text: str) -> list[int]:
    return [ALPHABET.index(c) + 1 for c in text]


def decode(logits: torch.Tensor) -> list[tuple[str, float]]:
    """Greedy CTC decoding -> (text, confidence = mean max-prob of emitted chars)."""
    prob = logits.softmax(-1)
    conf, idx = prob.max(-1)
    out = []
    for c, i in zip(conf, idx):
        chars, cs, prev = [], [], 0
        for p, k in zip(c.tolist(), i.tolist()):
            if k != prev and k != 0:
                chars.append(ALPHABET[k - 1])
                cs.append(p)
            prev = k
        out.append(("".join(chars), float(np.mean(cs)) if cs else 0.0))
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _batch(samples, rng, train):
    x = np.stack([to_input(augment(img, rng) if train else img) for img, _ in samples])[:, None]
    targets = [encode(t) for _, t in samples]
    return (torch.from_numpy(x), torch.tensor(sum(targets, []), dtype=torch.long),
            torch.tensor([len(t) for t in targets], dtype=torch.long))


def predict(model: CRNN, crops: list[np.ndarray], device=config.TORCH_DEVICE, bs: int = 128) -> list[tuple[str, float]]:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), bs):
            x = torch.from_numpy(np.stack([to_input(c) for c in crops[i:i + bs]])[:, None]).to(device)
            out += decode(model(x).cpu())
    return out


def train(train_samples, val_samples=None, epochs: int = config.CRNN_EPOCHS, bs: int = 32, lr: float = 1e-3,
          seed: int = config.SEED, device: str = config.TORCH_DEVICE, log_every: int = 5, verbose: bool = True):
    """Train a CRNN. If val_samples are given, keep the epoch with the best val exact match."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model = CRNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(train_samples) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    best, best_state, hist = -1.0, None, []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        idx = list(range(len(train_samples)))
        rng.shuffle(idx)
        tot = 0.0
        for i in range(0, len(idx), bs):
            x, y, yl = _batch([train_samples[j] for j in idx[i:i + bs]], rng, True)
            logits = model(x.to(device)).log_softmax(-1).permute(1, 0, 2)   # (T,B,C)
            il = torch.full((x.shape[0],), logits.shape[0], dtype=torch.long)
            loss = ctc(logits, y.to(device), il, yl)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item() * x.shape[0]
        rec = {"epoch": ep, "loss": tot / len(idx)}
        if val_samples:
            preds = predict(model, [c for c, _ in val_samples], device)
            rec["val_exact"] = float(np.mean([p == t for (p, _), (_, t) in zip(preds, val_samples)]))
            if rec["val_exact"] > best:
                best = rec["val_exact"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                rec["best"] = True
        hist.append(rec)
        if verbose and (ep % log_every == 0 or ep == epochs):
            print(f"epoch {ep:3d}  loss {rec['loss']:.3f}  val_exact {rec.get('val_exact', float('nan')):.3f}  "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


def save(model: CRNN, path=config.CRNN_WEIGHTS):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "alphabet": ALPHABET, "h": H, "w": W}, path)


def load(path=config.CRNN_WEIGHTS, device=config.TORCH_DEVICE) -> CRNN:
    ck = torch.load(path, map_location=device)
    assert ck["alphabet"] == ALPHABET
    m = CRNN().to(device)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


class CRNNEngine:
    """OCR engine interface: one fragment with the full predicted plate string."""

    def __init__(self, weights=config.CRNN_WEIGHTS, device: str = config.DEVICE):
        self.device = f"cuda:{device}" if str(device).isdigit() else device
        self.model = load(weights, self.device)

    def __call__(self, crop: np.ndarray) -> list[dict]:
        text, conf = predict(self.model, [crop], self.device)[0]
        return [{"text": text, "conf": conf, "x": 0.0}] if text else []


def cross_validate(folds: int = config.CV_FOLDS, epochs: int = config.CRNN_EPOCHS, seed: int = config.SEED,
                   device: str = config.TORCH_DEVICE) -> "pd.DataFrame":
    """K-fold CV over the dev set (train+val), folds grouped by plate text.

    Each fold trains on the other folds (rec + matched det crops) for a fixed number of epochs
    and is scored on its own recognition crops. Returns one row per fold.
    """
    import pandas as pd
    from src import metrics
    sp = splits.load_splits()
    dev = sp[sp.split.isin(["train", "val"]) & sp.text.notna()]
    texts = np.array(sorted(dev.text.unique()))
    np.random.default_rng(seed).shuffle(texts)
    fold_of = {t: i % folds for i, t in enumerate(texts)}
    det = data.load_detection_labels().set_index("img_id")
    crops = {}
    for r in dev.itertuples():
        if r.source == "rec":
            crops[("rec", r.img_id)] = data.rec_image(r.img_id)
        else:
            b = det.loc[r.img_id]
            crops[("det", r.img_id)] = data.det_image(r.img_id)[b.ymin:b.ymax, b.xmin:b.xmax]
    rows = []
    for k in range(folds):
        tr = [(crops[(r.source, r.img_id)], r.text) for r in dev.itertuples() if fold_of[r.text] != k]
        te = [(crops[(r.source, r.img_id)], r.text) for r in dev.itertuples()
              if fold_of[r.text] == k and r.source == "rec"]
        model, _ = train(tr, None, epochs=epochs, seed=seed + k, device=device, verbose=False)
        preds = predict(model, [c for c, _ in te], device)
        df = pd.DataFrame({"pred": [p for p, _ in preds], "text": [t for _, t in te]})
        m = metrics.text_metrics(df)
        rows.append({"fold": k, "n_train": len(tr), **m})
        print(f"fold {k}: exact {m['exact_match']:.3f}  CER {m['CER']:.3f}  (n={m['n']})", flush=True)
    return pd.DataFrame(rows)
