"""Stage 6 - turn OCR fragments into a plate string and validate it against config.PLATE_FORMATS.

Label format (same as the Zindi CSV): '117T3989' (T = تونس) or '103679N' (N = ن ت).

Options (each one measured separately in docs/results.csv):
- group_rule  'exact2': only exactly 2 digit groups -> L T R (v1)
              'outer' : leftmost and rightmost digit groups (middle = Arabic word misread)
- confusion   map O->0, I/l->1, B->8, S->5, Z->2 inside tokens that are otherwise digits
- min_conf    below this OCR confidence -> no answer (low-confidence fallback)
Never raises on unknown plate types: anything that matches no format -> '' (no answer).
"""
from __future__ import annotations

import re

import config

ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
CONFUSION = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1",
                           "i": "1", "B": "8", "S": "5", "s": "5", "Z": "2", "z": "2", "G": "6"})
DIGITISH = set("0123456789") | set("OoDQIl|iBSsZzG")


def _tokens(frags: list[dict], confusion: bool) -> list[tuple[str, float]]:
    """Digit groups left to right, each with the confidence of its fragment."""
    out = []
    for f in frags:
        t = f["text"].translate(ARABIC_INDIC)
        if confusion:
            # only inside tokens that contain a real digit and nothing but digit-like chars
            t = re.sub(r"[0-9OoDQIl|iBSsZzG]+",
                       lambda m: m.group().translate(CONFUSION) if re.search(r"\d", m.group()) else m.group(), t)
        out += [(m.group(), f["conf"]) for m in re.finditer(r"[0-9]+", t)]
    return out


def match_format(text: str, formats=config.PLATE_FORMATS) -> str | None:
    for f in formats:
        if re.fullmatch(f["regex"], text):
            return f["name"]
    return None


def display(text: str, formats=config.PLATE_FORMATS) -> str:
    """Human-readable plate, e.g. '117 تونس 3989'; returns the input if no format matches."""
    for f in formats:
        m = re.fullmatch(f["regex"], text)
        if m:
            return f["display"].format(**m.groupdict())
    return text


def ascii_display(text: str) -> str:
    """'117T3989' -> '117 TN 3989', '103679N' -> '103679 NT' (for cv2 drawing)."""
    if not text:
        return ""
    if text.endswith("N"):
        return f"{text[:-1]} NT"
    return text.replace("T", " TN ")


def to_plate(frags: list[dict], group_rule: str = config.POST_GROUP_RULE,
             confusion: bool = config.POST_CONFUSION, min_conf: float | None = config.POST_MIN_CONF) -> dict:
    toks = _tokens(frags, confusion)
    groups = [t for t, _ in toks]
    if group_rule == "exact2":
        raw = f"{groups[0]}T{groups[1]}" if len(groups) == 2 else (f"{groups[0]}N" if len(groups) == 1 else "")
        used = toks if len(groups) in (1, 2) else []
    elif group_rule == "outer":
        raw = f"{groups[0]}T{groups[-1]}" if len(groups) >= 2 else (f"{groups[0]}N" if groups else "")
        used = [toks[0], toks[-1]] if len(groups) >= 2 else toks
    else:
        raise ValueError(group_rule)
    conf = min((c for _, c in used), default=0.0)
    fmt = match_format(raw) if raw else None
    text = raw if fmt else ""
    low = min_conf is not None and text and conf < min_conf
    return {"text": "" if low else text, "raw": raw, "format": fmt, "conf": conf, "low_conf": bool(low)}
