#!/usr/bin/env python3
"""
Parse PluColl (CC BY 4.0, Zenodo 7894283) into compact BRUSH-compatible (N, 3) float16 trajectories:
  col 0: x (scaled to BRUSH units, ~35 px letter height, y-DOWN!)
  col 1: y (flipped to y-DOWN to match BRUSH & PenPal!)
  col 2: flag -> 0.0 = pen-down point, 1.0 = end of stroke (no recorded air), 2.0 = REAL recorded in-air (Z=0) point!

Splits strictly by writer (first 35 writers -> train, last 8 writers -> val) so val writers are unseen.
Saves -> ml/data/plucoll_prepared.pt
"""
import re
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PLUCOLL_DIR = ROOT / "data" / "plucoll" / "Plucoll-hwr-lbl"
OUT_PATH = ROOT / "data" / "plucoll_prepared.pt"


def parse_hwr(path: Path):
    """Parse one PluColl .hwr file (X Y Z at ~100Hz) -> (N, 3) float16 in BRUSH y-down scale, preserving real Z=0 air!"""
    try:
        arr = np.loadtxt(path, dtype=np.float32)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) < 8:
        return None
    # Trim leading/trailing pen-up samples (keep only real in-air motion BETWEEN pen-down strokes!)
    down_idx = np.nonzero(arr[:, 2] > 0)[0]
    if len(down_idx) < 6:
        return None
    arr = arr[down_idx[0] : down_idx[-1] + 1]
    if len(arr) < 6 or len(arr) > 2500:
        return None

    x = arr[:, 0].copy()
    y = -arr[:, 1].copy()  # Flip Wacom y-UP -> image y-DOWN (matches BRUSH!)
    is_down = arr[:, 2] > 0

    # Normalize to BRUSH-like ~32 px letter height (10-90th percentile of pen-down y)
    q10, q90 = np.percentile(y[is_down], [10, 90])
    h = float(q90 - q10)
    if h < 10.0:
        return None
    scale = 32.0 / h
    x = (x - float(x[is_down].min())) * scale
    y = (y - float(np.median(y[is_down]))) * scale

    # Encode flag: 0.0 = pen-down, 2.0 = real recorded pen-up (Z=0), 1.0 = final sample of word
    flag = np.where(is_down, 0.0, 2.0).astype(np.float32)
    flag[-1] = 1.0
    out = np.stack([x, y, flag], axis=1)
    if not np.all(np.isfinite(out)):
        return None
    return out.astype(np.float16)


def main():
    if not PLUCOLL_DIR.exists():
        raise SystemExit(f"PluColl directory not found: {PLUCOLL_DIR}")

    writers = sorted([p for p in PLUCOLL_DIR.iterdir() if p.is_dir()])
    train_by_writer = {}
    val_by_writer = {}
    n_train = n_val = n_air = 0

    for wi, wdir in enumerate(writers):
        is_val = wi >= max(1, len(writers) - 8)
        bucket = []
        for f in sorted(wdir.rglob("*.hwr")):
            # Filename format: <writer>-set<k>-<num>-<word>.hwr
            word = f.stem.split("-")[-1].lower().strip()
            if not re.fullmatch(r"[a-z]{2,20}", word):
                continue
            draw = parse_hwr(f)
            if draw is None:
                continue
            if np.any(draw[:, 2] > 1.5):
                n_air += 1
            bucket.append((word, draw))
        if len(bucket) < 10:
            continue
        if is_val:
            val_by_writer[wdir.name] = bucket
            n_val += len(bucket)
        else:
            train_by_writer[wdir.name] = bucket
            n_train += len(bucket)

    torch.save(
        {
            "train_by_writer": train_by_writer,
            "val_by_writer": val_by_writer,
        },
        OUT_PATH,
    )
    mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(
        f"PluColl ready: {len(train_by_writer)} train writers ({n_train:,} words) | "
        f"{len(val_by_writer)} val writers ({n_val:,} words) | "
        f"{n_air:,} with real recorded in-air strokes -> {OUT_PATH.name} ({mb:.1f} MB)"
    )


if __name__ == "__main__":
    main()
