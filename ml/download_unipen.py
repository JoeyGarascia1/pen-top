#!/usr/bin/env python3
"""
Download & prepare UNIPEN `train_r01_v07` (Zenodo record 1195803) into compact
PenTop-compatible float16 trajectories preserving REAL recorded `.PEN_UP` in-air
motion (`eos=0` pen-down, `eos=1` synthetic stroke break / end, `eos=2` real pen-up air)!

Verified empirically across all 52 UNIPEN organizations:
  - `.SEGMENT` indices count NON-EMPTY `.PEN_DOWN` and `.PEN_UP` component blocks.
  - All 52 UNIPEN organizations use +Y UP (Cartesian); we negate Y -> image +Y DOWN
    matching BRUSH, PenPal, PluColl, UJIpenchars2, and MathWriting, and assert upright
    orientation empirically on `6` vs `9`, `b,d` vs `p,q`, `L` vs `T,P`, `1,7` stroke
    direction, and vertical pen-down `dy` sign!
  - Deduplicates overlapping annotations across `data/6` & `data/7` and `data/1a..1c`.
  - Reserves 5% of UNIPEN writers deterministically for `val`.
  - Saves atomically -> `ml/data/unipen_prepared.pt` (float16) and deletes all raw
    archives / extracted temp directories immediately afterward!
"""
import argparse
import hashlib
import os
import re
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from model import CHAR_TO_IDX, normalize_target_text

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "unipen_prepared.pt"
ZENODO_API_URL = "https://zenodo.org/api/records/1195803"
ZENODO_FALLBACK_URL = "https://zenodo.org/api/records/1195803/files/unipen-CDROM-train_r01_v07.tgz/content"

SEG_RE = re.compile(r'^\.SEGMENT\s+(\S+)\s+(\S+)\s+(\S+)\s+"([^"]+)"')
DIGITS = set("0123456789")
LOWER = set("abcdefghijklmnopqrstuvwxyz")
UPPER = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
ASC_LOWER = set("bdhklt")
DESC_LOWER = set("gjpqy")


def parse_include_file(path: Path):
    """
    Parse one UNIPEN include `.dat` file into:
      - writer_id: str | None
      - comps: list of (kind, ndarray(M, 2) float32) for NON-EMPTY .PEN_DOWN (0) / .PEN_UP (2) blocks
    """
    writer_id = None
    comps = []
    cur_kind = None
    cur_pts = []
    try:
        lines = path.read_text(encoding="latin1", errors="ignore").splitlines()
    except Exception:
        return None, []

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith(".PEN_DOWN") or s.startswith(".PEN_UP"):
            if cur_pts:
                comps.append((cur_kind, np.asarray(cur_pts, dtype=np.float32)))
            cur_kind = 0 if s.startswith(".PEN_DOWN") else 2
            cur_pts = []
        elif s.startswith(".WRITER_ID"):
            parts = s.split(None, 1)
            if len(parts) > 1:
                cand = parts[1].strip()
                if cand and cand != "?":
                    writer_id = cand
        elif s.startswith("."):
            if cur_pts and (
                s.startswith(".DT")
                or s.startswith(".START_")
                or s.startswith(".END_")
                or s.startswith(".PAGE")
                or s.startswith(".WRITER")
            ):
                comps.append((cur_kind, np.asarray(cur_pts, dtype=np.float32)))
                cur_pts = []
                cur_kind = None
        elif cur_kind is not None:
            parts = s.split()
            if len(parts) >= 2:
                try:
                    cur_pts.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    pass
    if cur_pts:
        comps.append((cur_kind, np.asarray(cur_pts, dtype=np.float32)))
    return writer_id, comps


def parse_segment_slices(spec: str, comps: list):
    """
    Parse UNIPEN segment spec (e.g. '0-4', '73', '10-12,15', '4:2-6:10')
    -> list of (comp_idx, kind, ndarray(K, 2) float32) slices.
    """
    n_comps = len(comps)
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            sa_p = a.split(":")
            sb_p = b.split(":")
            sa = int(sa_p[0])
            sb = int(sb_p[0])
            pa = int(sa_p[1]) if len(sa_p) > 1 and sa_p[1].isdigit() else None
            pb = int(sb_p[1]) if len(sb_p) > 1 and sb_p[1].isdigit() else None
            if sa < 0 or sb >= n_comps or sa > sb:
                return []
            for k in range(sa, sb + 1):
                kind, pts = comps[k]
                if k == sa and k == sb:
                    sub = pts[pa : (pb + 1 if pb is not None else None)]
                elif k == sa and pa is not None:
                    sub = pts[pa:]
                elif k == sb and pb is not None:
                    sub = pts[: pb + 1]
                else:
                    sub = pts
                if len(sub) > 0:
                    out.append((k, kind, sub))
        else:
            sp = tok.split(":")
            k = int(sp[0])
            if k < 0 or k >= n_comps:
                return []
            kind, pts = comps[k]
            if len(sp) > 1 and sp[1].isdigit():
                p0 = int(sp[1])
                sub = pts[p0 : p0 + 1]
            else:
                sub = pts
            if len(sub) > 0:
                out.append((k, kind, sub))
    return out


def build_trajectory_ydown(slices: list, max_pts: int = 2200):
    """
    Convert raw UNIPEN (+Y UP) component slices -> Y-DOWN (N, 3) float32 [x, y, eos]
    preserving valid internal .PEN_UP air segments as eos=2.0 while trimming leading/trailing air
    and dropping corrupt out-of-bounds .PEN_UP tablet spikes.
    Returns (arr_f32, has_real_air) or (None, False).
    """
    down_positions = [i for i, (_, kind, _) in enumerate(slices) if kind == 0]
    if not down_positions:
        return None, False
    trimmed = slices[down_positions[0] : down_positions[-1] + 1]

    # Collect pen-down bounds first (in Y-DOWN coordinates: y_down = -y_raw)
    down_chunks = []
    for _, kind, pts in trimmed:
        if kind == 0:
            p = pts.copy()
            p[:, 1] = -p[:, 1]
            down_chunks.append(p)
    down_all = np.concatenate(down_chunks, axis=0)
    if len(down_all) < 4 or not np.all(np.isfinite(down_all)):
        return None, False

    x_min, x_max = float(down_all[:, 0].min()), float(down_all[:, 0].max())
    y_min, y_max = float(down_all[:, 1].min()), float(down_all[:, 1].max())
    h_box = max(1e-3, y_max - y_min)
    margin_x = max(h_box * 1.8, (x_max - x_min) * 0.25)
    margin_y = h_box * 2.0

    # Assemble alternating pen-down & valid real pen-up blocks
    blocks = []
    has_real_air = False
    for _, kind, pts in trimmed:
        p = pts.copy()
        p[:, 1] = -p[:, 1]
        if not np.all(np.isfinite(p)):
            continue
        # Deduplicate repeated consecutive identical points
        if len(p) > 2:
            keep = np.ones(len(p), dtype=bool)
            keep[1:] = (np.abs(np.diff(p[:, 0])) > 1e-4) | (np.abs(np.diff(p[:, 1])) > 1e-4)
            p = p[keep]
        if len(p) == 0:
            continue
        if kind == 2:
            # Validate .PEN_UP air segment: drop if empty, absurdly long, or jumps far outside tablet box (e.g. (0,0) glitch)
            if len(p) > 80:
                continue
            if (
                float(p[:, 0].min()) < x_min - margin_x
                or float(p[:, 0].max()) > x_max + margin_x
                or float(p[:, 1].min()) < y_min - margin_y
                or float(p[:, 1].max()) > y_max + margin_y
            ):
                continue
            # Merge adjacent air blocks if needed, or append
            blocks.append((2, p))
            has_real_air = True
        else:
            blocks.append((0, p))

    if not blocks or blocks[0][0] != 0 or blocks[-1][0] != 0:
        return None, False

    out_chunks = []
    for bi, (kind, p) in enumerate(blocks):
        if kind == 2:
            flags = np.full((len(p), 1), 2.0, dtype=np.float32)
        else:
            flags = np.zeros((len(p), 1), dtype=np.float32)
            # Mark end-of-stroke (1.0) if last block OR followed directly by another pen-down block (no recorded air)
            if bi == len(blocks) - 1 or blocks[bi + 1][0] == 0:
                flags[-1, 0] = 1.0
        out_chunks.append(np.concatenate([p, flags], axis=1))

    arr = np.concatenate(out_chunks, axis=0)
    if len(arr) < 4 or len(arr) > max_pts or not np.all(np.isfinite(arr)):
        return None, False
    arr[-1, 2] = 1.0
    return arr, has_real_air


def normalize_word_or_line(arr: np.ndarray, target_h: float = 34.0) -> np.ndarray | None:
    """Normalize a UNIPEN word/line (already Y-DOWN) to BRUSH/PluColl scale (~34 px q10-q90 height)."""
    dn = arr[:, 2] < 1.5
    if int(dn.sum()) < 6:
        return None
    x_dn = arr[dn, 0]
    y_dn = arr[dn, 1]
    x_span = float(x_dn.max() - x_dn.min())
    q10, q90 = np.percentile(y_dn, [10, 90])
    h = float(q90 - q10)
    if h < 1e-2 or x_span < 1e-2:
        return None
    # Reject absurd aspect ratios (corrupt segmentation or single dot)
    if x_span / h > 45.0 or x_span / h < 0.15:
        return None
    scale = target_h / h
    out = arr.copy()
    out[:, 0] = (out[:, 0] - float(x_dn.min())) * scale
    out[:, 1] = (out[:, 1] - float(np.median(y_dn))) * scale + 85.0
    out[-1, 2] = 1.0
    if not np.all(np.isfinite(out)):
        return None
    return out.astype(np.float16)


def normalize_isolated_char(ch: str, arr: np.ndarray) -> np.ndarray | None:
    """Normalize one UNIPEN isolated char (already Y-DOWN) to BRUSH baseline=100.0 typographic scale."""
    dn = arr[:, 2] < 1.5
    if int(dn.sum()) < 4:
        return None
    x_dn, y_dn = arr[dn, 0], arr[dn, 1]
    x_min, x_max = float(x_dn.min()), float(x_dn.max())
    y_min, y_max = float(y_dn.min()), float(y_dn.max())
    w, h = x_max - x_min, y_max - y_min
    if h < 1e-3 and w < 1e-3:
        return None
    denom = max(h, w * 0.35, 1e-3)

    if ch in DIGITS or ch in UPPER:
        target_h, y_top = 34.0, 66.0
    elif ch in ASC_LOWER:
        target_h, y_top = 38.0, 62.0
    elif ch in DESC_LOWER:
        target_h, y_top = 42.0, 74.0
    elif ch == "f":
        target_h, y_top = 46.0, 62.0
    elif ch == "i":
        target_h, y_top = 30.0, 70.0
    else:
        target_h, y_top = 24.0, 76.0

    scale = target_h / denom
    out = arr.copy()
    out[:, 0] = (out[:, 0] - x_min) * scale
    out[:, 1] = (out[:, 1] - y_min) * scale + y_top
    out[-1, 2] = 1.0
    if not np.all(np.isfinite(out)):
        return None
    return out.astype(np.float16)


def fetch_unipen_archive(archive_path: Path):
    """Resolve download URL via Zenodo API and download train_r01_v07 tarball."""
    url = ZENODO_FALLBACK_URL
    try:
        req = urllib.request.Request(ZENODO_API_URL, headers={"User-Agent": "PenTop-ML/1.0"})
        with urllib.request.urlopen(req, timeout=25) as r:
            import json
            meta = json.loads(r.read().decode("utf-8"))
        for f in meta.get("files", []):
            if "train_r01_v07" in f.get("key", ""):
                url = f["links"]["self"]
                break
    except Exception:
        pass
    print(f"Downloading UNIPEN train_r01_v07 from {url} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "PenTop-ML/1.0"})
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=300) as resp, open(archive_path, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)


def verify_upright_ydown(stats: dict):
    """Empirically verify all parsed UNIPEN strokes are upright Y-DOWN."""
    c6 = float(np.median(stats["6"]))
    c9 = float(np.median(stats["9"]))
    cb = float(np.median(stats["bd"]))
    cp = float(np.median(stats["pq"]))
    cl = float(np.median(stats["L"]))
    ct = float(np.median(stats["TP"]))
    vdy = float(np.mean(stats["vert_dy"]))
    print(
        f"Y-axis verification (UNIPEN post-flip Y-DOWN): "
        f"6={c6:.3f} > 9={c9:.3f} | bd={cb:.3f} > pq={cp:.3f} | "
        f"L={cl:.3f} > TP={ct:.3f} | steep_vert_dy={vdy:+.3f} (>0)"
    )
    assert c6 > c9 + 0.08, f"UNIPEN 6/9 check failed: {c6} vs {c9}"
    assert cb > cp + 0.08, f"UNIPEN bd/pq check failed: {cb} vs {cp}"
    assert cl > ct + 0.08, f"UNIPEN L/TP check failed: {cl} vs {ct}"
    assert vdy > 0.10, f"UNIPEN vertical stroke direction check failed: {vdy}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted-dir", type=str, default=str(DATA_DIR / "_tmp" / "unipen_extract"))
    ap.add_argument("--archive", type=str, default=str(DATA_DIR / "_tmp" / "unipen.tgz"))
    ap.add_argument("--keep-raw", action="store_true", help="Keep raw archive/extracted files (default: delete)")
    args = ap.parse_args()

    t0 = time.time()
    ext_dir = Path(args.extracted_dir)
    arch_path = Path(args.archive)
    unipen_root = ext_dir / "unipen" / "CDROM" / "train_r01_v07"

    try:
        if not unipen_root.exists():
            if not arch_path.exists():
                fetch_unipen_archive(arch_path)
            print(f"Extracting {arch_path} -> {ext_dir} ...", flush=True)
            ext_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(arch_path, "r:gz") as tf:
                tf.extractall(ext_dir)
        assert unipen_root.exists(), f"UNIPEN root not found at {unipen_root}"

        inc_root = unipen_root / "include"
        data_root = unipen_root / "data"

        inc_cache: dict[Path, tuple[str | None, list]] = {}

        def get_include(rel_path: str):
            p = inc_root / rel_path
            if p not in inc_cache:
                inc_cache[p] = parse_include_file(p)
            return inc_cache[p]

        # Storage buckets (split 95% train / 5% val by writer_id hash)
        train_lines: list[tuple[str, str, np.ndarray]] = []
        val_lines: list[tuple[str, str, np.ndarray]] = []
        train_words_by_writer: dict[str, list[tuple[str, np.ndarray]]] = {}
        val_words_by_writer: dict[str, list[tuple[str, np.ndarray]]] = {}
        train_chars_by_writer: dict[str, dict[str, list[np.ndarray]]] = {}
        val_chars_by_writer: dict[str, dict[str, list[np.ndarray]]] = {}
        train_upper_by_writer: dict[str, dict[str, list[np.ndarray]]] = {}
        train_digits_by_writer: dict[str, dict[str, list[np.ndarray]]] = {}

        MAX_CHARS_PER_WRITER_KEY = 15
        seen_segments = set()  # Deduplicate (inc_rel, comp_idx_tuple) across 6/7/8 and 1a/1b/1c
        n_air_lines = n_air_words = n_air_chars = 0
        all_writers = set()
        val_writers = set()
        verify_stats = {"6": [], "9": [], "bd": [], "pq": [], "L": [], "TP": [], "vert_dy": []}

        def is_val_writer(wid: str) -> bool:
            h = int(hashlib.md5(wid.encode("utf-8")).hexdigest()[:8], 16)
            return (h % 20) == 0

        # Order: 8 (sentences/phrases), 6 & 7 (words), 1a/1b/1c (digits/upper/lower chars)
        for cat in ("8", "6", "7", "1a", "1b", "1c"):
            cdir = data_root / cat
            if not cdir.exists():
                continue
            dat_files = sorted(cdir.rglob("*.dat"))
            cat_kept = 0
            for df in dat_files:
                org = df.relative_to(cdir).parts[0]
                try:
                    raw_lines = df.read_text(encoding="latin1", errors="ignore").splitlines()
                except Exception:
                    continue

                inc_rel = None
                segs = []
                for ln in raw_lines:
                    s = ln.strip()
                    if s.startswith(".INCLUDE"):
                        rel = s.split(None, 1)[1].strip()
                        if not rel.endswith(".doc") and (inc_root / rel).exists():
                            inc_rel = rel
                    elif s.startswith(".SEGMENT"):
                        m = SEG_RE.match(s)
                        if m:
                            segs.append((m.group(1), m.group(2), m.group(3), m.group(4)))

                if not inc_rel or not segs:
                    continue
                w_raw, comps = get_include(inc_rel)
                if not comps:
                    continue
                wid = f"{org}/{w_raw}" if w_raw else f"{org}/{Path(inc_rel).stem}"
                all_writers.add(wid)
                val_flag = is_val_writer(wid)
                if val_flag:
                    val_writers.add(wid)

                for stype, spec, qual, lbl in segs:
                    if qual.upper() == "BAD":
                        continue
                    if not lbl.isascii():
                        continue
                    slices = parse_segment_slices(spec, comps)
                    if not slices:
                        continue
                    seg_key = (inc_rel, cat in ("1a", "1b", "1c"), tuple(k for k, _, _ in slices))
                    if seg_key in seen_segments:
                        continue

                    if cat == "8":
                        norm = normalize_target_text(lbl)
                        if len(norm) < 3 or len(norm) > 46:
                            continue
                        if any(c not in CHAR_TO_IDX for c in norm):
                            continue
                        arr, has_air = build_trajectory_ydown(slices, max_pts=2200)
                        if arr is None:
                            continue
                        arr16 = normalize_word_or_line(arr, target_h=34.0)
                        if arr16 is None:
                            continue
                        seen_segments.add(seg_key)
                        if has_air:
                            n_air_lines += 1
                        if val_flag:
                            val_lines.append((wid, norm, arr16))
                        else:
                            train_lines.append((wid, norm, arr16))
                        cat_kept += 1

                    elif cat in ("6", "7"):
                        norm = normalize_target_text(lbl)
                        # Keep clean single words (no spaces) for per-writer sentence stitching
                        if " " in norm or len(norm) < 2 or len(norm) > 20:
                            continue
                        if any(c not in CHAR_TO_IDX for c in norm):
                            continue
                        arr, has_air = build_trajectory_ydown(slices, max_pts=1400)
                        if arr is None:
                            continue
                        arr16 = normalize_word_or_line(arr, target_h=34.0)
                        if arr16 is None:
                            continue
                        seen_segments.add(seg_key)
                        if has_air:
                            n_air_words += 1
                        # Collect vertical stroke direction sanity check
                        if len(verify_stats["vert_dy"]) < 5000:
                            dn = arr[:, 2] < 1.5
                            if dn.sum() >= 6:
                                d = np.diff(arr[dn, :2], axis=0)
                                steep = np.abs(d[:, 1]) > 2.2 * np.abs(d[:, 0])
                                if steep.any():
                                    verify_stats["vert_dy"].append(float(np.mean(np.sign(d[steep, 1]))))
                        dst = val_words_by_writer if val_flag else train_words_by_writer
                        dst.setdefault(wid, []).append((norm, arr16))
                        cat_kept += 1

                    else:
                        # Isolated characters: 1a (digits), 1b (upper), 1c (lower)
                        ch = lbl.strip()
                        if len(ch) != 1:
                            continue
                        if cat == "1a" and ch not in DIGITS:
                            continue
                        if cat == "1b" and ch not in UPPER:
                            continue
                        if cat == "1c" and ch not in LOWER:
                            continue
                        arr, has_air = build_trajectory_ydown(slices, max_pts=500)
                        if arr is None:
                            continue

                        # Collect empirical Y-DOWN verification stats before normalization
                        dn = arr[:, 2] < 1.5
                        y_dn = arr[dn, 1]
                        h_raw = float(y_dn.max() - y_dn.min())
                        if h_raw > 1e-3:
                            ym = (float(np.median(y_dn)) - float(y_dn.min())) / h_raw
                            if ch == "6" and len(verify_stats["6"]) < 1000:
                                verify_stats["6"].append(ym)
                            elif ch == "9" and len(verify_stats["9"]) < 1000:
                                verify_stats["9"].append(ym)
                            elif ch in ("b", "d") and len(verify_stats["bd"]) < 1000:
                                verify_stats["bd"].append(ym)
                            elif ch in ("p", "q") and len(verify_stats["pq"]) < 1000:
                                verify_stats["pq"].append(ym)
                            elif ch == "L" and len(verify_stats["L"]) < 1000:
                                verify_stats["L"].append(ym)
                            elif ch in ("T", "P") and len(verify_stats["TP"]) < 1000:
                                verify_stats["TP"].append(ym)

                        arr16 = normalize_isolated_char(ch, arr)
                        if arr16 is None:
                            continue
                        seen_segments.add(seg_key)
                        if has_air:
                            n_air_chars += 1

                        if val_flag:
                            if ch in LOWER or ch in DIGITS:
                                b = val_chars_by_writer.setdefault(wid, {}).setdefault(ch, [])
                                if len(b) < MAX_CHARS_PER_WRITER_KEY:
                                    b.append(arr16)
                                    cat_kept += 1
                        else:
                            if ch in LOWER:
                                b = train_chars_by_writer.setdefault(wid, {}).setdefault(ch, [])
                            elif ch in DIGITS:
                                b = train_digits_by_writer.setdefault(wid, {}).setdefault(ch, [])
                            else:
                                b = train_upper_by_writer.setdefault(wid, {}).setdefault(ch, [])
                            if len(b) < MAX_CHARS_PER_WRITER_KEY:
                                b.append(arr16)
                                cat_kept += 1

            print(f"  category {cat:2s}: scanned {len(dat_files):4d} files -> kept {cat_kept:,} clean items ({time.time() - t0:.1f}s)", flush=True)

        verify_upright_ydown(verify_stats)

        # Free raw include cache before saving
        inc_cache.clear()

        payload = {
            "train_lines": train_lines,
            "val_lines": val_lines,
            "train_words_by_writer": train_words_by_writer,
            "val_words_by_writer": val_words_by_writer,
            "train_chars_by_writer": train_chars_by_writer,
            "val_chars_by_writer": val_chars_by_writer,
            "train_digits_by_writer": train_digits_by_writer,
            "train_upper_by_writer": train_upper_by_writer,
        }
        tmp_out = str(OUT_PATH) + ".tmp"
        torch.save(payload, tmp_out)
        os.replace(tmp_out, OUT_PATH)

        mb = OUT_PATH.stat().st_size / (1024 * 1024)
        n_tr_w = sum(len(v) for v in train_words_by_writer.values())
        n_va_w = sum(len(v) for v in val_words_by_writer.values())
        n_tr_lo = sum(len(v) for b in train_chars_by_writer.values() for v in b.values())
        n_tr_dg = sum(len(v) for b in train_digits_by_writer.values() for v in b.values())
        n_tr_up = sum(len(v) for b in train_upper_by_writer.values() for v in b.values())
        print(
            f"UNIPEN ready -> {OUT_PATH.name} ({mb:.1f} MB) in {time.time() - t0:.1f}s | "
            f"writers={len(all_writers):,} (val={len(val_writers):,}) | "
            f"lines={len(train_lines):,} train / {len(val_lines):,} val ({n_air_lines:,} real air) | "
            f"words={n_tr_w:,} train / {n_va_w:,} val ({n_air_words:,} real air) | "
            f"chars: lower={n_tr_lo:,}, digits={n_tr_dg:,}, upper={n_tr_up:,} ({n_air_chars:,} real air)"
        )
    finally:
        if not args.keep_raw:
            if arch_path.exists():
                arch_path.unlink()
            if ext_dir.exists():
                # UNIPEN CD-ROM tar entries carry read-only (0555/0444) permissions; make writable before rmtree
                for root_p, dirs, files in os.walk(ext_dir):
                    try:
                        os.chmod(root_p, 0o755)
                    except OSError:
                        pass
                    for fn in files:
                        try:
                            os.chmod(os.path.join(root_p, fn), 0o644)
                        except OSError:
                            pass
                shutil.rmtree(ext_dir, ignore_errors=True)
            tmp_parent = DATA_DIR / "_tmp"
            if tmp_parent.exists() and not any(tmp_parent.iterdir()):
                tmp_parent.rmdir()
            print("Cleaned up raw UNIPEN archive and temp extracted files.", flush=True)


if __name__ == "__main__":
    main()
