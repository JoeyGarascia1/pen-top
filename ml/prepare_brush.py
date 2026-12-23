#!/usr/bin/env python3
"""
Preprocess all 170 writers of the BRUSH dataset into a single fast, low-RAM
PyTorch cache (`ml/data/brush_prepared.pt`) with strict writer-level splits:
  - Train: writers 0..149 (150 writers)
  - Val:   writers 150..169 (20 completely held-out writers)

Uses BRUSH's exact per-point character alignment (`label` matrix) to strip
unwanted symbol strokes (`;`, `[`, `"`, etc.) so the ink matches the normalized
target transcript with 100% alignment.
"""
import pickle
from pathlib import Path
import numpy as np
import torch

from model import CHAR_TO_IDX, normalize_target_text

ROOT = Path(__file__).resolve().parent
BRUSH_DIR = ROOT / "data" / "brush_raw" / "BRUSH"
OUT_PATH = ROOT / "data" / "brush_prepared.pt"

ALLOWED_CHARS = set(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'’`")


def clean_sample(sentence: str, drawing: np.ndarray, char_onehot: np.ndarray):
    """
    Strip non-vocabulary punctuation strokes using per-point character labels,
    returning clean (drawing_xy_eos [N, 3] float32, norm_text str) or None.
    """
    if not isinstance(sentence, str) or len(sentence) < 2:
        return None
    drawing = np.asarray(drawing, dtype=np.float32)
    if drawing.ndim != 2 or drawing.shape[1] != 3 or len(drawing) < 12:
        return None
    if not np.all(np.isfinite(drawing)):
        return None

    # Check if we have valid per-point character alignment (N, M)
    M = len(sentence)
    keep_mask = np.ones(len(drawing), dtype=bool)
    kept_chars = []

    if char_onehot is not None:
        oh = np.asarray(char_onehot)
        if oh.ndim == 2 and oh.shape[0] == len(drawing) and oh.shape[1] == M:
            pt_char_idx = oh.argmax(axis=1)
            pt_has_label = oh.max(axis=1) > 0.5
            allowed_char_indices = {i for i, ch in enumerate(sentence) if ch in ALLOWED_CHARS}
            # Require at least 70% of characters in sentence to be clean English/digits
            if len(allowed_char_indices) / max(1, M) < 0.70:
                return None

            # Drop points belonging to disallowed symbol characters (like '[', ';', '"')
            for i in range(len(drawing)):
                if pt_has_label[i] and int(pt_char_idx[i]) not in allowed_char_indices:
                    keep_mask[i] = False

            # Rebuild clean string keeping only allowed chars (replace others with space)
            cleaned_str = "".join(ch if ch in ALLOWED_CHARS else " " for ch in sentence)
        else:
            cleaned_str = sentence
    else:
        cleaned_str = sentence

    norm_text = normalize_target_text(cleaned_str)
    if len(norm_text) < 2 or len(norm_text) > 36:
        return None
    # Verify all target chars are in vocab
    if any(c not in CHAR_TO_IDX for c in norm_text):
        return None

    # Apply keep_mask and ensure EOS flags are preserved whenever points were cut
    if not np.all(keep_mask):
        kept_indices = np.nonzero(keep_mask)[0]
        if len(kept_indices) < 12:
            return None
        new_draw = drawing[kept_indices].copy()
        # If there was a gap in original indices, mark previous point as EOS
        for k in range(len(kept_indices) - 1):
            if kept_indices[k + 1] > kept_indices[k] + 1:
                new_draw[k, 2] = 1.0
        new_draw[-1, 2] = 1.0
        drawing = new_draw
    else:
        drawing = drawing.copy()
        drawing[-1, 2] = 1.0

    # Sanity check spatial span
    x_span = float(drawing[:, 0].max() - drawing[:, 0].min())
    y_span = float(drawing[:, 1].max() - drawing[:, 1].min())
    if x_span < 10.0 or y_span < 6.0:
        return None

    return drawing.astype(np.float16), norm_text


def main():
    writers = sorted(
        [p for p in BRUSH_DIR.iterdir() if p.is_dir() and p.name.isdigit()],
        key=lambda p: int(p.name),
    )
    print(f"Scanning {len(writers)} BRUSH writers ...")

    train_samples = []
    val_samples = []
    skipped = 0
    all_caps_count = 0

    for wdir in writers:
        wid = int(wdir.name)
        is_val = wid >= 150
        for f in sorted(wdir.iterdir()):
            if not f.is_file() or f.name.startswith("."):
                continue
            try:
                with open(f, "rb") as fp:
                    obj = pickle.load(fp)
                sent = obj[0]
                draw = obj[1]
                oh = obj[2] if len(obj) > 2 else None
                res = clean_sample(sent, draw, oh)
                if res is None:
                    skipped += 1
                    continue
                draw_f16, norm_text = res
                if sent.isupper():
                    all_caps_count += 1
                item = (wid, norm_text, draw_f16)
                if is_val:
                    val_samples.append(item)
                else:
                    train_samples.append(item)
            except Exception:
                skipped += 1

    print(
        f"Prepared BRUSH: train={len(train_samples)} (writers 0..149), "
        f"val={len(val_samples)} (writers 150..169), skipped={skipped}, all_caps={all_caps_count}"
    )
    print("Sample train texts:", [s[1] for s in train_samples[:8]])
    print("Sample val texts:  ", [s[1] for s in val_samples[:8]])

    torch.save({"train": train_samples, "val": val_samples}, OUT_PATH)
    print(f"Saved cache to {OUT_PATH} ({OUT_PATH.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
