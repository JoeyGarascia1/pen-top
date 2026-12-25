#!/usr/bin/env python3
"""
Stream-extract isolated human digits (0-9) and Latin letters (a-z, A-Z) directly
from Google Research's MathWriting 2024 dataset (`mathwriting-2024.tgz`) over HTTP
WITHOUT writing the 3.1 GB archive or extracted InkMLs to disk!

Sources extracted cleanly:
  - `mathwriting-2024/symbols/*.inkml` (isolated human symbols, ~6,423 files)
  - `mathwriting-2024/valid/*.inkml` & `mathwriting-2024/train/*.inkml` single-symbol
    & short pure-digit human expressions (stops immediately if `synthetic/` is reached
    once human splits are collected, keeping runtime and RAM lean!)

Normalization (Y-DOWN, baseline=100.0):
  - Digits `0-9` and Uppercase `A-Z`: height = 65.0 px sitting on baseline=100.0 ([35, 100])
  - Lowercase `a-z` kept strictly separate with realistic typographic proportions
    relative to baseline=100.0 (x-height ~43 px, ascenders ~65 px, descenders ~68 px)
  - Empirically verifies Y-DOWN orientation using `6` vs `9` and `b` vs `p` mass centers!

Saves atomically -> `ml/data/mathwriting_prepared.pt`:
  {
    "train_digits": dict[str, list[ndarray(N,3) float16]],
    "train_lower":  dict[str, list[ndarray(N,3) float16]],
    "train_upper":  dict[str, list[ndarray(N,3) float16]],
    "val_digits":   dict[str, list[ndarray(N,3) float16]],
    "val_lower":    dict[str, list[ndarray(N,3) float16]],
    "val_upper":    dict[str, list[ndarray(N,3) float16]],
  }
"""
import argparse
import hashlib
import os
import re
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "mathwriting_prepared.pt"
MATHWRITING_URL = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz"

DIGITS = set("0123456789")
LOWER = set("abcdefghijklmnopqrstuvwxyz")
UPPER = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
ASC_LOWER = set("bdhklt")
DESC_LOWER = set("gjpqy")

LABEL_RE = re.compile(r'<annotation\s+type="(?:normalizedLabel|label)">([^<]+)</annotation>')
TRACE_RE = re.compile(r"<trace[^>]*>([^<]+)</trace>")


def parse_inkml_fast(raw_text: str):
    """Fast regex InkML parser -> (label, ndarray(N, 3) float32 [x, y, eos]) or (None, None)."""
    labels = LABEL_RE.findall(raw_text)
    if not labels:
        return None, None
    label = labels[0].strip()
    if len(label) != 1 or not (label in DIGITS or label in LOWER or label in UPPER):
        return None, None

    traces = TRACE_RE.findall(raw_text)
    if not traces:
        return None, None

    pts_all = []
    for tr in traces:
        toks = tr.split(",")
        stroke_pts = []
        for tok in toks:
            parts = tok.strip().split()
            if len(parts) >= 2:
                try:
                    x = float(parts[0])
                    y = float(parts[1])
                except ValueError:
                    continue
                if np.isfinite(x) and np.isfinite(y):
                    stroke_pts.append((x, y, 0.0))
        if stroke_pts:
            # Drop duplicated identical consecutive points
            dedup = [stroke_pts[0]]
            for p in stroke_pts[1:]:
                if abs(p[0] - dedup[-1][0]) > 1e-3 or abs(p[1] - dedup[-1][1]) > 1e-3:
                    dedup.append(p)
            dedup[-1] = (dedup[-1][0], dedup[-1][1], 1.0)
            pts_all.extend(dedup)

    if len(pts_all) < 4 or len(pts_all) > 600:
        return None, None
    arr = np.asarray(pts_all, dtype=np.float32)
    return label, arr


def normalize_symbol(ch: str, arr: np.ndarray) -> np.ndarray | None:
    """
    Normalize one isolated symbol into Y-DOWN baseline=100.0 coordinates:
      - Digits '0'-'9' and Uppercase 'A'-'Z': height ~65 px on baseline 100 ([35, 100])
      - Lowercase x-height: height ~43 px on baseline 100 ([57, 100])
      - Lowercase ascenders (b,d,h,k,l,t): height ~65 px on baseline 100 ([35, 100])
      - Lowercase descenders (g,j,p,q,y): height ~68 px, top at 57, bottom at 125
      - 'f': height ~74 px ([35, 109]), 'i': height ~54 px ([46, 100])
    """
    x_min, x_max = float(arr[:, 0].min()), float(arr[:, 0].max())
    y_min, y_max = float(arr[:, 1].min()), float(arr[:, 1].max())
    w = x_max - x_min
    h = y_max - y_min
    if h < 1e-3 and w < 1e-3:
        return None
    # Guard against near-horizontal degenerate strokes (e.g. flat line labeled '1')
    denom = max(h, w * 0.35, 1e-3)

    if ch in DIGITS or ch in UPPER:
        target_h = 65.0
        y_top = 100.0 - target_h
    elif ch in ASC_LOWER:
        target_h = 65.0
        y_top = 100.0 - target_h
    elif ch in DESC_LOWER:
        target_h = 68.0
        y_top = 57.0
    elif ch == "f":
        target_h = 74.0
        y_top = 35.0
    elif ch == "i":
        target_h = 54.0
        y_top = 46.0
    else:
        target_h = 43.0
        y_top = 100.0 - target_h

    scale = target_h / denom
    out = arr.copy()
    out[:, 0] = (out[:, 0] - x_min) * scale
    out[:, 1] = (out[:, 1] - y_min) * scale + y_top
    out[-1, 2] = 1.0
    if not np.all(np.isfinite(out)):
        return None
    return out.astype(np.float16)


def verify_y_down_orientation(raw_stats: dict[str, list[float]]):
    """
    Verify Y-DOWN using vertical normalized mass center (med(y) - min(y)) / (max(y) - min(y)):
    In Y-DOWN coordinates, '6' and 'b' have loops at the BOTTOM (> 0.50), while '9' and 'p'
    have loops at the TOP (< 0.50).
    """
    c6 = float(np.median(raw_stats["6"])) if raw_stats.get("6") else None
    c9 = float(np.median(raw_stats["9"])) if raw_stats.get("9") else None
    cb = float(np.median(raw_stats["b"])) if raw_stats.get("b") else None
    cp = float(np.median(raw_stats["p"])) if raw_stats.get("p") else None
    print(f"Y-axis verification (MathWriting normalized vertical mass center, Y-DOWN => 6>9 and b>p): "
          f"6={c6:.3f}, 9={c9:.3f}, b={cb:.3f}, p={cp:.3f}")
    assert c6 is not None and c9 is not None and c6 > c9 + 0.05, f"MathWriting 6/9 Y-axis check failed! 6={c6}, 9={c9}"
    assert cb is not None and cp is not None and cb > cp + 0.05, f"MathWriting b/p Y-axis check failed! b={cb}, p={cp}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-digits", type=int, default=800, help="Max train samples per digit 0-9")
    ap.add_argument("--cap-letters", type=int, default=350, help="Max train samples per letter a-z/A-Z")
    ap.add_argument("--symbols-only", action="store_true", help="Stop immediately after symbols/ directory")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_digits: dict[str, list[np.ndarray]] = {c: [] for c in sorted(DIGITS)}
    train_lower: dict[str, list[np.ndarray]] = {c: [] for c in sorted(LOWER)}
    train_upper: dict[str, list[np.ndarray]] = {c: [] for c in sorted(UPPER)}
    val_digits: dict[str, list[np.ndarray]] = {c: [] for c in sorted(DIGITS)}
    val_lower: dict[str, list[np.ndarray]] = {c: [] for c in sorted(LOWER)}
    val_upper: dict[str, list[np.ndarray]] = {c: [] for c in sorted(UPPER)}
    raw_mass_y: dict[str, list[float]] = {c: [] for c in ("6", "9", "b", "p")}

    print(f"Streaming {MATHWRITING_URL} (zero tarball disk storage!) ...", flush=True)
    t0 = time.time()
    seen_dirs = set()
    files_scanned = 0
    matched_by_dir: dict[str, int] = {}

    req = urllib.request.Request(MATHWRITING_URL, headers={"User-Agent": "PenTop-ML/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        tf = tarfile.open(fileobj=resp, mode="r|gz")
        for m in tf:
            parts = m.name.split("/")
            subdir = parts[1] if len(parts) > 1 else ""
            if subdir and subdir not in seen_dirs:
                seen_dirs.add(subdir)
                print(
                    f"  [{time.time() - t0:5.1f}s] entering {subdir}/ "
                    f"(digits={sum(len(v) for v in train_digits.values())}, "
                    f"lower={sum(len(v) for v in train_lower.values())}, "
                    f"upper={sum(len(v) for v in train_upper.values())})",
                    flush=True,
                )
                # Abort as soon as we've finished symbols/ if --symbols-only,
                # OR if we hit synthetic/ after already finishing symbols/ + train/ + valid/
                if args.symbols_only and "symbols" in seen_dirs and subdir != "symbols" and len(matched_by_dir.get("symbols", 0) if isinstance(matched_by_dir.get("symbols"), list) else [1]) > 0:
                    if subdir not in ("symbols", "symbols.jsonl", "synthetic-bboxes.jsonl"):
                        print("  Finished symbols/ (--symbols-only), closing stream.", flush=True)
                        break
                if subdir == "synthetic" and "symbols" in seen_dirs and "train" in seen_dirs:
                    print("  Finished all human splits (symbols/train/valid), skipping synthetic/!", flush=True)
                    break

            if not m.isfile() or not m.name.endswith(".inkml"):
                continue
            if subdir not in ("symbols", "train", "valid", "test"):
                continue

            files_scanned += 1
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            raw_text = fobj.read().decode("utf-8", errors="ignore")
            label, arr = parse_inkml_fast(raw_text)
            if label is None:
                continue

            if label in raw_mass_y and len(raw_mass_y[label]) < 400:
                ymin, ymax = float(arr[:, 1].min()), float(arr[:, 1].max())
                if ymax - ymin > 1e-3:
                    raw_mass_y[label].append((float(np.median(arr[:, 1])) - ymin) / (ymax - ymin))

            norm_arr = normalize_symbol(label, arr)
            if norm_arr is None:
                continue

            # Deterministic split: valid/ or test/ -> val; symbols/ -> 10% val by sampleId hash; train/ -> train
            if subdir in ("valid", "test"):
                is_val = True
            elif subdir == "symbols":
                h_int = int(hashlib.md5(Path(m.name).stem.encode()).hexdigest()[:8], 16)
                is_val = (h_int % 10) == 0
            else:
                is_val = False

            if label in DIGITS:
                dst = val_digits[label] if is_val else train_digits[label]
                cap = 150 if is_val else args.cap_digits
            elif label in LOWER:
                dst = val_lower[label] if is_val else train_lower[label]
                cap = 80 if is_val else args.cap_letters
            else:
                dst = val_upper[label] if is_val else train_upper[label]
                cap = 80 if is_val else args.cap_letters

            if len(dst) < cap:
                dst.append(norm_arr)
                matched_by_dir[subdir] = matched_by_dir.get(subdir, 0) + 1

            # Early stop if ALL buckets hit full caps (even before end of train/)
            if (
                "symbols" in seen_dirs
                and all(len(v) >= args.cap_digits for v in train_digits.values())
                and all(len(v) >= args.cap_letters for v in train_lower.values())
                and all(len(v) >= args.cap_letters for v in train_upper.values())
            ):
                print("  All digit/letter caps reached! Stopping stream early.", flush=True)
                break

    verify_y_down_orientation(raw_mass_y)

    # Drop empty keys if any
    payload = {
        "train_digits": {k: v for k, v in train_digits.items() if v},
        "train_lower": {k: v for k, v in train_lower.items() if v},
        "train_upper": {k: v for k, v in train_upper.items() if v},
        "val_digits": {k: v for k, v in val_digits.items() if v},
        "val_lower": {k: v for k, v in val_lower.items() if v},
        "val_upper": {k: v for k, v in val_upper.items() if v},
    }
    tmp_out = str(OUT_PATH) + ".tmp"
    torch.save(payload, tmp_out)
    os.replace(tmp_out, OUT_PATH)

    mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(
        f"MathWriting ready -> {OUT_PATH.name} ({mb:.2f} MB) in {time.time() - t0:.1f}s | "
        f"scanned={files_scanned:,} inkmls, kept_by_dir={matched_by_dir} | "
        f"train_digits={sum(len(v) for v in payload['train_digits'].values()):,} ({len(payload['train_digits'])} cls), "
        f"train_lower={sum(len(v) for v in payload['train_lower'].values()):,} ({len(payload['train_lower'])} cls), "
        f"train_upper={sum(len(v) for v in payload['train_upper'].values()):,} ({len(payload['train_upper'])} cls), "
        f"val_digits={sum(len(v) for v in payload['val_digits'].values()):,}"
    )


if __name__ == "__main__":
    main()
