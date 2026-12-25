#!/usr/bin/env python3
"""
Expand `breitburg/penpal` from 4,920 -> ~50,000 deduplicated clean train lines
by reading ONLY (`author`, `text`, `strokes`) directly from HuggingFace's remote
Parquet file via Polars HTTP range streaming (skipping the 2.7 GB `preview` PNG
column completely -> zero giant temp files on disk!).

CRITICAL INVARIANT:
  - Preserves the EXACT existing `penpal_prepared.pt["val"]` split (the 2 held-out
    styles: authors 2011 and 2012) verbatim so all dev/sealed-test benchmarks stay
    100% comparable!
  - Excludes held-out val authors (11, 12) from `train`.
  - Writes atomically via `.pt.tmp` + `os.replace()`.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from model import CHAR_TO_IDX, normalize_target_text

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "data" / "penpal_prepared.pt"
PARQUET_URL = "https://huggingface.co/datasets/breitburg/penpal/resolve/main/train.parquet"


def convert_penpal_strokes(strokes_obj) -> np.ndarray | None:
    if not strokes_obj:
        return None
    pts_all = []
    for word_group in strokes_obj:
        if not word_group:
            continue
        for stroke_dict in word_group:
            pts = stroke_dict.get("points") if isinstance(stroke_dict, dict) else None
            if not pts:
                continue
            valid_pts = []
            for p in pts:
                x = p.get("x")
                y = p.get("y")
                if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
                    valid_pts.append([float(x), float(y), 0.0])
            if valid_pts:
                valid_pts[-1][2] = 1.0
                pts_all.extend(valid_pts)

    if len(pts_all) < 12 or len(pts_all) > 3500:
        return None
    arr = np.asarray(pts_all, dtype=np.float32)
    x_span = float(arr[:, 0].max() - arr[:, 0].min())
    q10, q90 = np.percentile(arr[:, 1], [10, 90])
    h = float(q90 - q10)
    if x_span < 2.0 or h < 1.0:
        return None

    scale = 65.0 / h
    arr[:, 0] = (arr[:, 0] - float(arr[:, 0].min())) * scale
    arr[:, 1] = (arr[:, 1] - float(np.median(arr[:, 1]))) * scale + 85.0
    arr[-1, 2] = 1.0
    if not np.all(np.isfinite(arr)):
        return None
    return arr.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=50000, help="Target clean deduplicated train lines")
    ap.add_argument("--max-len", type=int, default=44, help="Max normalized text length")
    ap.add_argument("--force", action="store_true", help="Re-build even if already expanded")
    args = ap.parse_args()

    existing_val = None
    val_auth_ids = {2011, 2012}  # default held-out styles (raw author 11, 12)
    if OUT_PATH.exists():
        old = torch.load(OUT_PATH, weights_only=False)
        existing_val = old["val"]
        val_auth_ids = {int(s[0]) for s in existing_val}
        print(
            f"Loaded existing {OUT_PATH.name}: train={len(old['train']):,}, "
            f"val={len(existing_val):,} (held-out authors={sorted(val_auth_ids)})",
            flush=True,
        )
        if len(old["train"]) >= args.target - 1000 and not args.force:
            print("Already expanded to target size; use --force to rebuild.")
            return
        del old

    raw_val_auths = sorted(a - 2000 for a in val_auth_ids)
    val_texts = {s[1] for s in existing_val} if existing_val else set()

    import polars as pl

    print(
        f"Streaming remote Parquet columns (author, text, strokes) from breitburg/penpal "
        f"(excluding held-out authors {raw_val_auths}) ...",
        flush=True,
    )
    t0 = time.time()

    # Read across the 300k rows in strided slices so we sample uniformly across the whole corpus
    # without ever touching the 2.7 GB `preview` PNG column.
    chunk_size = 5000
    # 16 well-spaced slices of 5,000 rows = 80,000 raw rows across [0, 300k)
    offsets = [i * 18500 for i in range(16)]
    train_pp = []
    seen_pairs = set()   # deduplicate exact (author, normalized_text)
    text_counts: dict[str, int] = {}
    MAX_PER_TEXT = 2     # keep at most 2 distinct styles per identical text for rich diversity

    for idx, off in enumerate(offsets, 1):
        if len(train_pp) >= args.target:
            break
        df = (
            pl.scan_parquet(PARQUET_URL)
            .slice(off, chunk_size)
            .filter(~pl.col("author").is_in(raw_val_auths))
            .select(["author", "text", "strokes"])
            .collect()
        )
        authors_col = df["author"].to_list()
        texts_col = df["text"].to_list()
        strokes_col = df["strokes"].to_list()

        for auth, txt, strokes in zip(authors_col, texts_col, strokes_col):
            if auth is None or not isinstance(txt, str):
                continue
            wid = 2000 + int(auth)
            if wid in val_auth_ids:
                continue
            norm = normalize_target_text(txt)
            if len(norm) < 3 or len(norm) > args.max_len:
                continue
            if norm in val_texts:
                continue
            if any(c not in CHAR_TO_IDX for c in norm):
                continue
            pair = (wid, norm)
            if pair in seen_pairs or text_counts.get(norm, 0) >= MAX_PER_TEXT:
                continue
            arr = convert_penpal_strokes(strokes)
            if arr is None:
                continue
            seen_pairs.add(pair)
            text_counts[norm] = text_counts.get(norm, 0) + 1
            train_pp.append((wid, norm, arr))
            if len(train_pp) >= args.target:
                break

        print(
            f"  slice {idx:2d}/{len(offsets)} (off={off:6d}, {time.time() - t0:5.1f}s) -> "
            f"{len(train_pp):,} clean deduplicated train lines ({len(text_counts):,} unique texts)",
            flush=True,
        )

    assert existing_val is not None and len(existing_val) > 0, "Expected existing penpal val split!"
    train_auths = sorted({s[0] for s in train_pp})
    assert set(train_auths).isdisjoint(val_auth_ids), "Val author leaked into train!"

    tmp_out = str(OUT_PATH) + ".tmp"
    torch.save({"train": train_pp, "val": existing_val}, tmp_out)
    os.replace(tmp_out, OUT_PATH)

    mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(
        f"PenPal expanded -> {OUT_PATH.name} ({mb:.1f} MB) | "
        f"train={len(train_pp):,} ({len(text_counts):,} unique texts, {len(train_auths)} train styles: {train_auths}) | "
        f"val={len(existing_val):,} (EXACT preserved, styles={sorted(val_auth_ids)})"
    )
    print("Sample expanded PenPal texts:", [s[1] for s in train_pp[:6]])


if __name__ == "__main__":
    main()
