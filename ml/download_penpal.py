#!/usr/bin/env python3
"""
Download ~7,000 synthetic English handwriting lines from HuggingFace's
open `breitburg/penpal` dataset via the lightweight JSON `/rows` API
(avoiding the 2.7 GB preview-PNG Parquet file) -> `ml/data/penpal_prepared.pt`.
"""
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from model import CHAR_TO_IDX, normalize_target_text

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "data" / "penpal_prepared.pt"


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

    if len(pts_all) < 12:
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
    return arr.astype(np.float16)


def fetch_chunk(offset: int, length: int = 100):
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset=breitburg%2Fpenpal&config=default&split=train&offset={offset}&length={length}"
    )
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PenTop-ML/1.0"})
            with urllib.request.urlopen(req, timeout=35) as r:
                data = json.loads(r.read().decode("utf-8"))
            out = []
            for item in data.get("rows", []):
                row = item.get("row", {})
                txt = row.get("text")
                if not isinstance(txt, str):
                    continue
                norm = normalize_target_text(txt)
                if len(norm) < 3 or len(norm) > 42:
                    continue
                if any(c not in CHAR_TO_IDX for c in norm):
                    continue
                arr = convert_penpal_strokes(row.get("strokes"))
                if arr is None:
                    continue
                auth = int(row.get("author") or 0)
                out.append((2000 + auth, norm, arr))
            return out
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return []


def main():
    if OUT_PATH.exists():
        print(f"{OUT_PATH} already exists.")
        return

    # Polite paced fetch: 70 chunks spread across the 300k dataset (~6,000-6,500 clean natural English sentences, zero HF 429!)
    offsets = [i * 4000 for i in range(70)]
    print(f"Streaming {len(offsets)} paced chunks (7,000 raw English sentence rows) from breitburg/penpal ...", flush=True)
    t0 = time.time()

    all_samples = []
    for idx, off in enumerate(offsets, 1):
        res = fetch_chunk(off, 100)
        all_samples.extend(res)
        if idx % 10 == 0 or idx == len(offsets):
            print(
                f"  {idx}/{len(offsets)} chunks ({time.time() - t0:.1f}s) -> {len(all_samples):,} clean sentences",
                flush=True,
            )
        time.sleep(0.25)

    authors = sorted({s[0] for s in all_samples})
    val_auths = set(authors[-2:]) if len(authors) >= 6 else set()
    train_pp = [s for s in all_samples if s[0] not in val_auths]
    val_pp = [s for s in all_samples if s[0] in val_auths]
    if len(val_pp) < 400:
        val_pp = all_samples[-1200:]
        train_pp = all_samples[:-1200]

    print(f"PenPal ready: train={len(train_pp):,}, val={len(val_pp):,}, authors={len(authors)}")
    print("Sample PenPal texts:", [s[1] for s in train_pp[:6]])
    torch.save({"train": train_pp, "val": val_pp}, OUT_PATH)
    print(f"Saved -> {OUT_PATH} ({OUT_PATH.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
