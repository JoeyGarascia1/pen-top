#!/usr/bin/env python3
"""
PenTop v2 Dataset Builder:
  1. Extracts from BRUSH (170 real human writers):
     - Full clean phrases (writers 0..149 train, 150..169 held-out val)
     - Per-writer REAL HUMAN WORDS (for same-writer random sentence remixing!)
     - Per-writer REAL HUMAN CHARACTERS (for synthesizing infinite everyday English
       sentences from our 46.7k-word lexicon in authentic human handwriting!)
  2. Auto-detects & parses IAM-OnDB if dropped into `ml/data/` (either Kaggle
     zip `iamondb*`/`archive*.zip` or extracted `lineStrokes` + `ascii` XMLs).

Output: `ml/data/v2_dataset.pt`
"""
import json
import os
import pickle
import re
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import torch

from model import CHAR_TO_IDX, normalize_target_text

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BRUSH_DIR = DATA_DIR / "brush_raw" / "BRUSH"
LEXICON_PATH = ROOT.parent / "models" / "lexicon-50k.json"
OUT_PATH = DATA_DIR / "v2_dataset.pt"

ALLOWED_CHARS = set(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'’`")


def _clean_brush_drawing(sentence: str, drawing: np.ndarray, oh: np.ndarray, separate_upper: bool = True):
    """Returns (clean_phrase_draw, norm_phrase, word_list, char_list, upper_char_list) for one BRUSH file."""
    if not isinstance(sentence, str) or len(sentence) < 2:
        return None
    drawing = np.asarray(drawing, dtype=np.float32)
    if drawing.ndim != 2 or drawing.shape[1] != 3 or len(drawing) < 12 or not np.all(np.isfinite(drawing)):
        return None

    M = len(sentence)
    has_oh = oh is not None and np.asarray(oh).shape == (len(drawing), M)
    words_out = []
    chars_out = []
    upper_chars_out = []

    if has_oh:
        oh_arr = np.asarray(oh)
        pt_ci = oh_arr.argmax(axis=1)
        pt_has = oh_arr.max(axis=1) > 0.5

        # 1. Slice clean individual words & characters using exact per-point labels!
        # Find maximal alphabetic/apostrophe word spans in sentence
        for m in re.finditer(r"[A-Za-z0-9']+", sentence):
            w_raw = m.group(0)
            w_norm = normalize_target_text(w_raw)
            if len(w_norm) < 1 or len(w_norm) > 18:
                continue
            c_start, c_end = m.start(), m.end()
            mask = pt_has & (pt_ci >= c_start) & (pt_ci < c_end)
            idxs = np.nonzero(mask)[0]
            if len(idxs) >= 6:
                sub = drawing[idxs].copy()
                for k in range(len(idxs) - 1):
                    if idxs[k + 1] > idxs[k] + 1:
                        sub[k, 2] = 1.0
                sub[-1, 2] = 1.0
                if (sub[:, 0].max() - sub[:, 0].min()) > 4.0 and (sub[:, 1].max() - sub[:, 1].min()) > 4.0:
                    # Normalize x origin to 0, keep original baseline y (BRUSH baseline=100!)
                    sub[:, 0] -= sub[:, 0].min()
                    words_out.append((w_norm, sub.astype(np.float16)))

        # Slice individual characters (preserving vertical position relative to BRUSH baseline=100!)
        # Bug #5 fix: keep lowercase a-z/0-9/' strictly separate from uppercase A-Z for train writers
        # so mid-word stitched letters never spike into capital letters!
        for ci, ch in enumerate(sentence):
            is_upper = len(ch) == 1 and ch.isupper() and ch.isascii()
            c = ch if (separate_upper and is_upper) else ch.lower()
            if c in ("’", "`"):
                c = "'"
            c_check = c.lower()
            if c_check not in CHAR_TO_IDX or c_check in (" ", "<blank>"):
                continue
            idxs = np.nonzero(pt_has & (pt_ci == ci))[0]
            if len(idxs) >= 4:
                sub = drawing[idxs].copy()
                for k in range(len(idxs) - 1):
                    if idxs[k + 1] > idxs[k] + 1:
                        sub[k, 2] = 1.0
                sub[-1, 2] = 1.0
                if (sub[:, 0].max() - sub[:, 0].min()) >= 1.5 or (sub[:, 1].max() - sub[:, 1].min()) >= 4.0:
                    sub[:, 0] -= sub[:, 0].min()
                    if separate_upper and is_upper:
                        upper_chars_out.append((c, sub.astype(np.float16)))
                    else:
                        chars_out.append((c, sub.astype(np.float16)))

        # 2. Build clean full phrase (drop disallowed punctuation points cleanly)
        allowed_idx = {i for i, ch in enumerate(sentence) if ch in ALLOWED_CHARS}
        if len(allowed_idx) / max(1, M) < 0.70:
            return None, None, words_out, chars_out, upper_chars_out
        keep = np.ones(len(drawing), dtype=bool)
        for i in range(len(drawing)):
            if pt_has[i] and int(pt_ci[i]) not in allowed_idx:
                keep[i] = False
        cleaned_str = "".join(ch if ch in ALLOWED_CHARS else " " for ch in sentence)
        kept_indices = np.nonzero(keep)[0]
        if len(kept_indices) < 12:
            return None, None, words_out, chars_out, upper_chars_out
        phrase_draw = drawing[kept_indices].copy()
        for k in range(len(kept_indices) - 1):
            if kept_indices[k + 1] > kept_indices[k] + 1:
                phrase_draw[k, 2] = 1.0
        phrase_draw[-1, 2] = 1.0
    else:
        cleaned_str = sentence
        phrase_draw = drawing.copy()
        phrase_draw[-1, 2] = 1.0

    norm_phrase = normalize_target_text(cleaned_str)
    if len(norm_phrase) < 2 or len(norm_phrase) > 38:
        return None, None, words_out, chars_out, upper_chars_out
    if (phrase_draw[:, 0].max() - phrase_draw[:, 0].min()) < 10.0 or (phrase_draw[:, 1].max() - phrase_draw[:, 1].min()) < 6.0:
        return None, None, words_out, chars_out, upper_chars_out

    return phrase_draw.astype(np.float16), norm_phrase, words_out, chars_out, upper_chars_out


def _parse_iam_line_xml(xml_path: Path):
    """Parse an IAM-OnDB lineStrokes XML file into (N, 3) float32 [x, y, eos] (y down)."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        strokes = []
        for stroke_el in root.findall(".//Stroke"):
            pts = []
            for pt in stroke_el.findall("Point"):
                x = float(pt.attrib["x"])
                y = float(pt.attrib["y"])
                pts.append([x, y, 0.0])
            if pts:
                pts[-1][2] = 1.0
                strokes.extend(pts)
        if len(strokes) < 12:
            return None
        arr = np.asarray(strokes, dtype=np.float32)
        # IAM-OnDB whiteboard y increases downward in XML (scale to ~BRUSH height ~65px)
        arr[:, 0] -= arr[:, 0].min()
        q10, q90 = np.percentile(arr[:, 1], [10, 90])
        h = max(10.0, float(q90 - q10))
        scale = 65.0 / h
        arr[:, 0] *= scale
        arr[:, 1] = (arr[:, 1] - float(np.median(arr[:, 1]))) * scale + 85.0
        return arr.astype(np.float16)
    except Exception:
        return None


def try_load_iamondb():
    """
    Auto-detect IAM-OnDB if user dropped Kaggle archive or extracted folder into ml/data/.
    Returns (iam_train, iam_val) lists of (writer_id_str, norm_text, draw_f16).
    """
    iam_dir = DATA_DIR / "iamondb"
    # Auto-extract any Kaggle zip dropped into ml/data/
    for zpath in list(DATA_DIR.glob("*.zip")) + list(iam_dir.glob("*.zip") if iam_dir.exists() else []):
        if "iam" in zpath.name.lower() or "archive" in zpath.name.lower():
            if not (iam_dir / ".extracted").exists():
                print(f"Found Kaggle IAM archive {zpath.name}, extracting into {iam_dir} ...")
                iam_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(iam_dir)
                # Also extract nested .tar.gz if present (lineStrokes-all.tar.gz / ascii-all.tar.gz)
                for tgz in iam_dir.rglob("*.tar.gz"):
                    print(f"  Extracting nested {tgz.name} ...")
                    with tarfile.open(tgz, "r:gz") as tf:
                        tf.extractall(iam_dir)
                (iam_dir / ".extracted").write_text("ok")

    if not iam_dir.exists():
        return [], []

    # Build map of line_id -> transcript from ascii/*.txt files
    transcripts = {}
    for txt_file in iam_dir.rglob("*.txt"):
        raw = txt_file.read_text(encoding="utf-8", errors="ignore")
        if "CSR:" not in raw:
            continue
        lines_part = raw.split("CSR:", 1)[1].strip().splitlines()
        stem = txt_file.stem  # e.g., a01-000u
        line_idx = 1
        for ln in lines_part:
            ln = ln.strip()
            if not ln:
                continue
            transcripts[f"{stem}-{line_idx:02d}"] = ln
            line_idx += 1

    if not transcripts:
        return [], []

    iam_train = []
    iam_val = []
    xml_files = sorted(iam_dir.rglob("*.xml"))
    for xf in xml_files:
        line_id = xf.stem
        txt = transcripts.get(line_id)
        if not txt:
            continue
        norm = normalize_target_text(txt)
        if len(norm) < 3 or len(norm) > 55:
            continue
        draw = _parse_iam_line_xml(xf)
        if draw is None:
            continue
        # Deterministic writer/form split: hold out ~12% by form prefix hash
        form_prefix = line_id.split("-")[0]
        wid = 1000 + (abs(hash(form_prefix)) % 500)
        is_val = (abs(hash(line_id.rsplit("-", 1)[0])) % 9) == 0
        if is_val:
            iam_val.append((wid, norm, draw))
        else:
            iam_train.append((wid, norm, draw))

    print(f"Loaded IAM-OnDB! train={len(iam_train)}, val={len(iam_val)}")
    return iam_train, iam_val


def main():
    writers = sorted(
        [p for p in BRUSH_DIR.iterdir() if p.is_dir() and p.name.isdigit()],
        key=lambda p: int(p.name),
    )
    print(f"Building PenTop v2 dataset from {len(writers)} BRUSH writers ...")

    # Preserve sealed val splits (writers 150..169) verbatim if v2_dataset.pt already exists!
    existing_val = None
    if OUT_PATH.exists():
        prev = torch.load(OUT_PATH, weights_only=False)
        existing_val = {
            "val_phrases": prev["val_phrases"],
            "val_words_by_writer": prev["val_words_by_writer"],
            "val_chars_by_writer": prev["val_chars_by_writer"],
        }
        del prev

    train_phrases = []
    val_phrases = []
    train_words_by_writer: dict[int, list] = {}
    val_words_by_writer: dict[int, list] = {}
    train_chars_by_writer: dict[int, dict[str, list]] = {}
    train_upper_chars_by_writer: dict[int, dict[str, list]] = {}
    val_chars_by_writer: dict[int, dict[str, list]] = {}

    MAX_CHARS_PER_KEY = 20  # Cap per (writer, char) to keep RAM/disk compact while preserving rich variety

    for wdir in writers:
        wid = int(wdir.name)
        is_val = wid >= 150
        if is_val and existing_val is not None:
            continue
        w_words = val_words_by_writer.setdefault(wid, []) if is_val else train_words_by_writer.setdefault(wid, [])
        w_chars = val_chars_by_writer.setdefault(wid, {}) if is_val else train_chars_by_writer.setdefault(wid, {})
        w_uppers = None if is_val else train_upper_chars_by_writer.setdefault(wid, {})

        for f in sorted(wdir.iterdir()):
            if not f.is_file() or not f.name.isdigit():  # "_inter" files are 5x-scale copies of the same drawings
                continue
            try:
                with open(f, "rb") as fp:
                    obj = pickle.load(fp)
                sent = obj[0]
                draw = obj[1]
                oh = obj[2] if len(obj) > 2 else None
                res = _clean_brush_drawing(sent, draw, oh, separate_upper=(not is_val))
                if res is None:
                    continue
                p_draw, p_text, words, chars, uppers = res
                if p_draw is not None and p_text is not None:
                    if is_val:
                        val_phrases.append((wid, p_text, p_draw))
                    else:
                        train_phrases.append((wid, p_text, p_draw))
                for w_norm, w_draw in words:
                    w_words.append((w_norm, w_draw))
                for ch, c_draw in chars:
                    bucket = w_chars.setdefault(ch, [])
                    if len(bucket) < MAX_CHARS_PER_KEY:
                        bucket.append(c_draw)
                if w_uppers is not None:
                    for ch, c_draw in uppers:
                        bucket = w_uppers.setdefault(ch, [])
                        if len(bucket) < MAX_CHARS_PER_KEY:
                            bucket.append(c_draw)
            except Exception:
                continue

    if existing_val is not None:
        val_phrases = existing_val["val_phrases"]
        val_words_by_writer = existing_val["val_words_by_writer"]
        val_chars_by_writer = existing_val["val_chars_by_writer"]

    iam_train, iam_val = try_load_iamondb()

    # Load top 12,000 everyday English words for real-human character-stitched sentence synthesis!
    lex_data = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    common_words = [w for w in lex_data["words"][:12000] if len(w) >= 1 and len(w) <= 12]

    tot_tr_words = sum(len(v) for v in train_words_by_writer.values())
    tot_tr_chars = sum(len(b) for d in train_chars_by_writer.values() for b in d.values())
    tot_tr_uppers = sum(len(b) for d in train_upper_chars_by_writer.values() for b in d.values())
    print(
        f"BRUSH ready: train_phrases={len(train_phrases)}, val_phrases={len(val_phrases)} | "
        f"sliced_train_words={tot_tr_words:,} | sliced_train_lower_chars={tot_tr_chars:,} | "
        f"sliced_train_upper_chars={tot_tr_uppers:,} | IAM train={len(iam_train)}, val={len(iam_val)}"
    )

    tmp_out = str(OUT_PATH) + ".tmp"
    torch.save(
        {
            "train_phrases": train_phrases,
            "val_phrases": val_phrases,
            "iam_train": iam_train,
            "iam_val": iam_val,
            "train_words_by_writer": train_words_by_writer,
            "val_words_by_writer": val_words_by_writer,
            "train_chars_by_writer": train_chars_by_writer,
            "train_upper_chars_by_writer": train_upper_chars_by_writer,
            "val_chars_by_writer": val_chars_by_writer,
            "common_words": common_words,
        },
        tmp_out,
    )
    os.replace(tmp_out, OUT_PATH)
    print(f"Saved v2 dataset cache -> {OUT_PATH} ({OUT_PATH.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
