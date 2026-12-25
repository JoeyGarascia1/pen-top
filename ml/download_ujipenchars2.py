#!/usr/bin/env python3
"""
Download & prepare UJIpenchars2 (UCI ML Repository #177, CC BY 4.0):
  - 60 writers (W01..W40 train, W41..W60 val — exact official split)
  - 62 ASCII alphanumeric classes kept strictly separate:
      * lowercase: 'a'..'z'
      * uppercase: 'A'..'Z'
      * digits:    '0'..'9'
  - Per-writer coordinate normalization preserving true tablet box baseline,
    ascenders, descenders, and Y-DOWN image coordinates matching BRUSH.
  - Saves atomically -> ml/data/ujipenchars2_prepared.pt (float16)
  - Deletes temporary zip immediately after extraction.
"""
import io
import os
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "ujipenchars2_prepared.pt"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/177/uji+pen+characters+version+2.zip"

LOWER_SET = set("abcdefghijklmnopqrstuvwxyz")
UPPER_SET = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGIT_SET = set("0123456789")
X_HEIGHT_CHARS = set("acemnorsuvwxz")


def parse_ujipenchars2_text(raw_text: str):
    """Parse ujipenchars2.txt -> raw per-writer dict[writer_id -> dict[char -> list[ndarray(N,3)]]]."""
    lines = raw_text.splitlines()
    raw_by_writer: dict[int, dict[str, list[np.ndarray]]] = {}

    i, n = 0, len(lines)
    while i < n:
        ln = lines[i].strip()
        if ln.startswith("WORD "):
            parts = ln.split()
            if len(parts) >= 3:
                label = parts[1]
                sample_id = parts[2]
                m = re.search(r"W(\d+)", sample_id)
                wid = int(m.group(1)) if m else None
                i += 1
                num_strokes = 0
                if i < n and lines[i].strip().startswith("NUMSTROKES"):
                    num_strokes = int(lines[i].strip().split()[1])
                    i += 1
                pts_all = []
                for _ in range(num_strokes):
                    if i >= n:
                        break
                    sln = lines[i].strip()
                    i += 1
                    if "#" not in sln:
                        continue
                    coords = sln.split("#", 1)[1].strip().split()
                    if len(coords) < 2:
                        continue
                    vals = [float(v) for v in coords]
                    m_pts = len(vals) // 2
                    if m_pts < 1:
                        continue
                    stroke = np.zeros((m_pts, 3), dtype=np.float32)
                    stroke[:, 0] = vals[0 : 2 * m_pts : 2]
                    stroke[:, 1] = vals[1 : 2 * m_pts : 2]
                    stroke[-1, 2] = 1.0
                    pts_all.append(stroke)
                if (
                    wid is not None
                    and len(label) == 1
                    and (label in LOWER_SET or label in UPPER_SET or label in DIGIT_SET)
                    and pts_all
                ):
                    arr = np.concatenate(pts_all, axis=0)
                    if len(arr) >= 4 and np.all(np.isfinite(arr)):
                        raw_by_writer.setdefault(wid, {}).setdefault(label, []).append(arr)
                continue
        i += 1
    return raw_by_writer


def normalize_writer_chars(char_map: dict[str, list[np.ndarray]], target_x_height: float = 24.0):
    """
    Normalize all characters of ONE writer with a single scale & baseline derived from
    their lowercase x-height letters so ascenders, descenders, caps, and digits keep
    authentic relative typography (baseline = 100.0, Y-DOWN matching BRUSH).
    """
    x_heights = []
    baselines = []
    for ch in X_HEIGHT_CHARS:
        for arr in char_map.get(ch, []):
            h = float(arr[:, 1].max() - arr[:, 1].min())
            if h > 10.0:
                x_heights.append(h)
                baselines.append(float(np.percentile(arr[:, 1], 95)))
    if not x_heights:
        all_h = [float(a[:, 1].max() - a[:, 1].min()) for ds in char_map.values() for a in ds]
        h_ref = float(np.median(all_h)) if all_h else 400.0
        y_base = float(np.median([float(a[:, 1].max()) for ds in char_map.values() for a in ds]))
    else:
        h_ref = float(np.median(x_heights))
        y_base = float(np.median(baselines))

    scale = target_x_height / max(20.0, h_ref)

    lower_out: dict[str, list[np.ndarray]] = {}
    upper_out: dict[str, list[np.ndarray]] = {}
    digit_out: dict[str, list[np.ndarray]] = {}

    for ch, draws in char_map.items():
        if ch in LOWER_SET:
            dst = lower_out
        elif ch in UPPER_SET:
            dst = upper_out
        elif ch in DIGIT_SET:
            dst = digit_out
        else:
            continue
        cleaned = []
        for arr in draws:
            a = arr.copy()
            # Deduplicate repeated consecutive identical points within a stroke (common in Wacom logs)
            keep = np.ones(len(a), dtype=bool)
            if len(a) > 2:
                same = (np.abs(np.diff(a[:, 0])) < 1e-3) & (np.abs(np.diff(a[:, 1])) < 1e-3) & (a[:-1, 2] < 0.5)
                keep[1:] = ~same
            a = a[keep]
            if len(a) < 3:
                continue
            a[:, 0] = (a[:, 0] - float(a[:, 0].min())) * scale
            a[:, 1] = (a[:, 1] - y_base) * scale + 100.0
            a[-1, 2] = 1.0
            if np.all(np.isfinite(a)):
                cleaned.append(a.astype(np.float16))
        if cleaned:
            dst[ch] = cleaned

    return lower_out, upper_out, digit_out


def verify_upright_y_down(lower_by_writer: dict[int, dict[str, list[np.ndarray]]]):
    """Empirically verify Y-DOWN orientation: ascenders (b,d) must have smaller min_y than descenders (p,q,g,y)."""
    asc_min, desc_max = [], []
    for bank in lower_by_writer.values():
        for ch in ("b", "d", "h", "k"):
            for a in bank.get(ch, []):
                asc_min.append(float(a[:, 1].min()))
        for ch in ("p", "q", "g", "y"):
            for a in bank.get(ch, []):
                desc_max.append(float(a[:, 1].max()))
    med_asc_min = float(np.median(asc_min))
    med_desc_max = float(np.median(desc_max))
    print(f"Y-axis verification (UJIpenchars2, baseline=100, Y-DOWN expected): "
          f"ascenders min_y={med_asc_min:.1f} (<100), descenders max_y={med_desc_max:.1f} (>100)")
    assert med_asc_min < 85.0 and med_desc_max > 105.0, (
        f"UJIpenchars2 Y-axis orientation failed check! asc_min={med_asc_min}, desc_max={med_desc_max}"
    )


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_zip = DATA_DIR / "_tmp_ujipenchars2.zip"
    print(f"Downloading UJIpenchars2 from {UCI_ZIP_URL} ...", flush=True)
    req = urllib.request.Request(UCI_ZIP_URL, headers={"User-Agent": "PenTop-ML/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            tmp_zip.write_bytes(resp.read())
        print(f"Downloaded {tmp_zip.stat().st_size / (1024 * 1024):.2f} MB", flush=True)

        with zipfile.ZipFile(tmp_zip, "r") as zf:
            raw_text = zf.read("ujipenchars2.txt").decode("latin1")
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()

    raw_by_writer = parse_ujipenchars2_text(raw_text)
    train_lower, train_upper, train_digits = {}, {}, {}
    val_lower, val_upper, val_digits = {}, {}, {}

    for wid in sorted(raw_by_writer):
        lo, up, dg = normalize_writer_chars(raw_by_writer[wid])
        # Official split: writers 1..40 -> train, writers 41..60 -> val
        if wid <= 40:
            if lo:
                train_lower[wid] = lo
            if up:
                train_upper[wid] = up
            if dg:
                train_digits[wid] = dg
        else:
            if lo:
                val_lower[wid] = lo
            if up:
                val_upper[wid] = up
            if dg:
                val_digits[wid] = dg

    verify_upright_y_down(train_lower)

    n_tr_lo = sum(len(v) for b in train_lower.values() for v in b.values())
    n_tr_up = sum(len(v) for b in train_upper.values() for v in b.values())
    n_tr_dg = sum(len(v) for b in train_digits.values() for v in b.values())
    n_va_lo = sum(len(v) for b in val_lower.values() for v in b.values())
    n_va_up = sum(len(v) for b in val_upper.values() for v in b.values())
    n_va_dg = sum(len(v) for b in val_digits.values() for v in b.values())

    payload = {
        "train_lower": train_lower,
        "train_upper": train_upper,
        "train_digits": train_digits,
        "val_lower": val_lower,
        "val_upper": val_upper,
        "val_digits": val_digits,
    }
    tmp_out = str(OUT_PATH) + ".tmp"
    torch.save(payload, tmp_out)
    os.replace(tmp_out, OUT_PATH)

    mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(
        f"UJIpenchars2 ready -> {OUT_PATH.name} ({mb:.2f} MB) | "
        f"train writers={len(train_lower)} (lower={n_tr_lo:,}, upper={n_tr_up:,}, digits={n_tr_dg:,}) | "
        f"val writers={len(val_lower)} (lower={n_va_lo:,}, upper={n_va_up:,}, digits={n_va_dg:,})"
    )


if __name__ == "__main__":
    main()
