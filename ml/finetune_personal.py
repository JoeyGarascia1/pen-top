#!/usr/bin/env python3
"""
PenTop Personal Fine-Tuner (~2-4 min on Apple Silicon MPS).

Supports Monocular (`PenTop v4`, 19-ch -> `models/pentop-ctc.onnx`),
Dual-Camera Stereo 3D v4 (`12-ch -> models/pentop-v4-stereo.onnx`), and
Dual-Camera Stereo 3D v5 (`18-ch, T=640, SC-CTC/RoPE/LayerNorm -> models/pentop-v4-stereo.onnx`).

Usage:
  python3 ml/finetune_personal.py                # auto-detects stereo vs mono samples
  python3 ml/finetune_personal.py --stereo       # fine-tune Stereo 3D model on ml/data/personal/
  python3 ml/finetune_personal.py --stereo --refit-all  # final refit on all 50 clips after validation
  python3 ml/finetune_personal.py --mono         # force 19-ch monocular fine-tuning

Key anti-overfitting & small-data multipliers:
  - Full multi-writer replay via `loader_v4.Generator(PACKED)` (50% personal / 50% general replay)
  - CTC forced-aligned personal word slicing & sentence remixing (25% full + 25% remixed personal words)
  - Discriminative learning rates (stem/early conv > mid conv > attention tail) + L2-SP base-weight anchor
  - Multi-task CTC + intermediate/SC-CTC + stereo pen-down supervision + EMA shadow weights (0.992)
  - Full stereo augmentations (1-cam occlusion spans, paper Z-tilt, tempo warp, rotation, scale/shear)
  - Two gates before the browser model is replaced: a 90% chance of a real gain on held-out personal prompts (paired resampling),
    and at most +1.5 points CER on general dev lines, for one and for two cameras
  - One-camera mode reads camera 1 of two-camera recordings from `stereoRawLines`
  - With about 20 lines use --folds 5: every line is used for training and for testing, but never both at once
"""
import argparse
import collections
import copy
import functools
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import PenTopCTCNet, IN_FEATURES, NUM_CLASSES, encode_text, greedy_ctc_decode, normalize_target_text
from model_v4 import PenTopV4, ChannelLayerNorm
from features_v4 import extract_v4
from features_stereo import (
    F_STEREO,
    F_STEREO_V5,
    MAX_STEPS_STEREO,
    MAX_STEPS_STEREO_V5,
    STEP_RATIO_STEREO,
    extract_stereo_12ch,
    extract_stereo_18ch,
)
from pentop_physics import extract_continuous_features
from pentop_physics_v2 import apply_spec_augment, sample_to_v2_features
from pentop_physics_v3 import extract_11ch_features, sample_to_v3_features
import loader_v4
import plug_v4
import sim_stereo
import sim_stereo_v5
import evalkit
from beam_search import WordLexicon, ctc_prefix_beam_search, compute_cer_wer, levenshtein

def _v4_steps():
    """Input length of the one-camera model that is installed (its metadata says so)."""
    try:
        return int(json.loads((Path(__file__).resolve().parent.parent / "models" / "pentop-ctc-meta.json").read_text())["maxSteps"])
    except (OSError, KeyError, ValueError):
        return 448


V4_STEPS = _v4_steps()
os.environ.setdefault("PENTOP_V4_STEPS", str(V4_STEPS))
try:                                              # training physics with slower writing, tracker drift and real hand motion
    import sim_stereo_v6 as REPLAY_STEREO
    import plug_v4r as REPLAY_MONO
except ImportError as err:
    print(f"WARNING: {err}. General lines are simulated with the OLD hand motion, so the tuned model will be worse.", flush=True)
    REPLAY_STEREO, REPLAY_MONO = sim_stereo_v5, plug_v4

ROOT = Path(__file__).resolve().parent
PERSONAL_DIR = ROOT / "data" / "personal"
CKPT_DIR = ROOT / "checkpoints"
V2_DATA = ROOT / "data" / "v2_dataset.pt"
LEXICON_PATH = ROOT.parent / "models" / "lexicon-50k.json"

# Dedicated 10-prompt sealed personal eval set (indices 40-49 of the 50-prompt stereo coverage deck)
SEALED_PERSONAL_EVAL_PROMPTS = {
    normalize_target_text(s)
    for s in [
        "the train arrives in ten minutes",
        "my notebook sits flat on the desk",
        "we won't need extra time tonight",
        "green leaves cover the narrow path",
        "bring three pens and some paper",
        "a gentle breeze blew across town",
        "check page 48 for chapter 9 notes",
        "it's hard to read messy scribbles",
        "six quick foxes jumped the fence",
        "pack 120 boxes before 7 35 pm",
    ]
}


def _safe_load_json(path: Path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def ctc_forced_align(log_probs: np.ndarray, target_ids: list[int], return_score: bool = False):
    """Exact vectorized NumPy CTC Viterbi forced alignment.
    Returns list of (char_idx_in_target, start_frame, end_frame) (or (spans, frame_lp) if return_score=True)
    or None if alignment fails.
    """
    T, C = log_probs.shape
    L = len(target_ids)
    if L == 0 or T < L:
        return None
    S = 2 * L + 1
    ext = np.zeros(S, dtype=np.int32)
    ext[1::2] = target_ids
    emit = np.asarray(log_probs, dtype=np.float64)[:, ext]
    skip = np.zeros(S, dtype=bool)
    if S > 3:
        skip[3::2] = ext[3::2] != ext[1:-2:2]

    neg_inf = -1e18
    dp = np.full(S, neg_inf, dtype=np.float64)
    dp[0] = emit[0, 0]
    if S > 1:
        dp[1] = emit[0, 1]
    back = np.zeros((T, S), dtype=np.int8)

    for t in range(1, T):
        p0 = dp
        p1 = np.empty(S, dtype=np.float64)
        p1[0] = neg_inf
        p1[1:] = dp[:-1]
        p2 = np.full(S, neg_inf, dtype=np.float64)
        if S > 2:
            p2[2:] = np.where(skip[2:], dp[:-2], neg_inf)
        best = p0.copy()
        step = np.zeros(S, dtype=np.int8)
        m1 = p1 > best
        best = np.where(m1, p1, best)
        step = np.where(m1, 1, step)
        m2 = p2 > best
        best = np.where(m2, p2, best)
        step = np.where(m2, 2, step)
        back[t] = step
        dp = best + emit[t]

    end_s = S - 1 if (S == 1 or dp[S - 1] >= dp[S - 2]) else S - 2
    if dp[end_s] < -1e12:
        return None

    path = np.zeros(T, dtype=np.int32)
    cur = end_s
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur -= int(back[t, cur])

    # Extract [start_frame, end_frame] for each target character index i (state 2*i + 1)
    spans = []
    for i in range(L):
        st = 2 * i + 1
        frames = np.where(path == st)[0]
        if len(frames) == 0:
            return None
        spans.append((i, int(frames[0]), int(frames[-1])))
    if return_score:
        frame_lp = emit[np.arange(T), path]
        return spans, frame_lp
    return spans


def slice_personal_stereo_words(model, train_items, device, in_features: int, max_steps: int):
    """Run CTC forced alignment on labeled personal stereo clips to slice clean individual real 3D words."""
    model.eval()
    words = []
    use_18 = in_features >= F_STEREO_V5
    with torch.no_grad():
        for xy, z, zv, t_sec, dp, mm, z_thresh, text, _ in train_items:
            parts = text.split()
            if len(parts) < 2:
                continue
            target_ids = encode_text(text)
            if use_18:
                res = extract_stereo_18ch(
                    xy, z, t_sec, d_page=dp, miss_mm=mm, z_valid=zv, z_thresh_mm=z_thresh, max_steps=max_steps, return_clock=True
                )
            else:
                res = extract_stereo_12ch(
                    xy, z, t_sec, z_valid=zv, z_thresh_mm=z_thresh, max_steps=max_steps, return_clock=True
                )
            if res[0] is None:
                continue
            feats, cum, g = res
            x_t = torch.from_numpy(feats).unsqueeze(0).to(device)
            lp = model(x_t, torch.tensor([len(feats)], device=device))[0][0, : (len(feats) + 1) // 2].cpu().numpy()
            aligned = ctc_forced_align(lp, target_ids, return_score=True)
            if not aligned:
                continue
            spans, frame_lp = aligned
            if len(spans) != len(text):
                continue

            # Walk word character ranges in `text`
            char_pos = 0
            for wi, wtxt in enumerate(parts):
                c0 = char_pos
                c1 = char_pos + len(wtxt) - 1
                char_pos = c1 + 2  # skip space
                if c1 >= len(spans):
                    break
                # Per-character / span log-prob quality filter: skip badly misaligned word slices (< -3.5/frame)
                char_lps = [frame_lp[spans[ci][1] : spans[ci][2] + 1] for ci in range(c0, c1 + 1)]
                mean_char_lp = float(np.mean(np.concatenate(char_lps))) if char_lps else -1e9
                mean_span_lp = float(np.mean(frame_lp[spans[c0][1] : spans[c1][2] + 1]))
                if mean_char_lp < -3.5 or mean_span_lp < -3.5:
                    continue
                # Expand slightly into half of adjacent space blanks, map stride-2 output frame -> input step -> raw sample idx
                f0 = max(0, spans[c0][1] * 2 - 2)
                f1 = min(len(g) - 1, spans[c1][2] * 2 + 2)
                s0 = int(np.searchsorted(cum, g[f0], side="left"))
                s1 = int(np.searchsorted(cum, g[f1], side="right"))
                s0 = max(0, min(len(xy) - 1, s0))
                s1 = max(s0 + 1, min(len(xy), s1))
                if s1 - s0 < 8:
                    continue
                w_xy = xy[s0:s1].copy()
                w_z = z[s0:s1].copy()
                w_zv = zv[s0:s1].copy()
                w_t = t_sec[s0:s1] - t_sec[s0]
                w_dp = dp[s0:s1].copy() if dp is not None else None
                w_mm = mm[s0:s1].copy() if mm is not None else None
                # Measure local height H for clean stitching
                dn = (w_zv > 0.5) & (w_z < z_thresh)
                ys = w_xy[dn, 1] if int(dn.sum()) >= 6 else w_xy[:, 1]
                h_est = max(2.5, float(np.percentile(ys, 90) - np.percentile(ys, 10)))
                words.append((w_xy, w_z, w_zv, w_t, w_dp, w_mm, z_thresh, wtxt, h_est))
    return words


def stitch_personal_stereo_words(word_bank, rng: np.random.Generator, n_words: int = 3):
    """Stitch 2-5 sliced real personal stereo words into a novel 3D sentence with minimum-jerk inter-word lifts."""
    chosen = [word_bank[int(rng.integers(0, len(word_bank)))] for _ in range(n_words)]
    out_xy, out_z, out_zv, out_t, out_dp, out_mm, texts = [], [], [], [], [], [], []
    has_dp = all(w[4] is not None for w in chosen)
    has_mm = all(w[5] is not None for w in chosen)
    z_thresh = float(np.median([w[6] for w in chosen]))
    # Measure user's typical lift height from lifted samples across chosen words
    lifted = [w[1][(w[2] > 0.5) & (w[1] > z_thresh)] for w in chosen]
    lifted = np.concatenate([a for a in lifted if len(a)]) if any(len(a) for a in lifted) else np.array([2.2])
    lift_peak = float(np.clip(np.percentile(lifted, 75), 1.4, 5.5))

    x_cursor = 0.0
    t_cursor = 0.0
    total_chars = 0
    for w_xy, w_z, w_zv, w_t, w_dp, w_mm, _, wtxt, h_est in chosen:
        if total_chars + len(wtxt) + 1 > 34 and out_xy:
            break
        wx = w_xy.copy()
        dn = (w_zv > 0.5) & (w_z < z_thresh)
        x_min = float(wx[dn, 0].min()) if int(dn.sum()) >= 4 else float(wx[:, 0].min())
        y_med = float(np.median(wx[dn, 1])) if int(dn.sum()) >= 4 else float(np.median(wx[:, 1]))
        wx[:, 0] -= x_min
        wx[:, 1] -= y_med

        if out_xy:
            gap_x = h_est * float(rng.uniform(0.55, 1.15))
            x_next = x_cursor + gap_x
            y_jit = float(rng.uniform(-0.08, 0.08)) * h_est
            wx[:, 0] += x_next
            wx[:, 1] += y_jit

            # Smooth 3D minimum-jerk air bridge from previous word's end to next word's start
            p0 = out_xy[-1][-1]
            p1 = wx[0]
            n_air = int(rng.integers(5, 13))
            u = np.linspace(0.0, 1.0, n_air + 2, dtype=np.float64)[1:-1]
            s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            b_xy = np.stack([p0[0] + (p1[0] - p0[0]) * s, p0[1] + (p1[1] - p0[1]) * s], axis=1)
            b_z = lift_peak * float(rng.uniform(0.8, 1.25)) * np.sin(np.pi * u)
            b_zv = np.ones(n_air, dtype=np.float64)
            dt_air = float(rng.uniform(0.014, 0.022))
            b_t = t_cursor + np.arange(1, n_air + 1, dtype=np.float64) * dt_air
            t_cursor = float(b_t[-1]) + dt_air
            out_xy.append(b_xy)
            out_z.append(b_z)
            out_zv.append(b_zv)
            out_t.append(b_t)
            if has_dp:
                d0 = out_dp[-1][-1]
                d1 = w_dp[0]
                b_dp = d0[None, :] * (1.0 - s[:, None]) + d1[None, :] * s[:, None]
                b_dp /= np.maximum(1e-6, np.linalg.norm(b_dp, axis=1, keepdims=True))
                out_dp.append(b_dp)
            if has_mm:
                out_mm.append(np.full(n_air, 0.55, dtype=np.float64))
        else:
            wx[:, 0] += x_cursor

        wt = w_t - w_t[0] + t_cursor
        t_cursor = float(wt[-1]) + 0.016
        x_cursor = float(wx[dn, 0].max()) if int(dn.sum()) >= 4 else float(wx[:, 0].max())
        out_xy.append(wx)
        out_z.append(w_z)
        out_zv.append(w_zv)
        out_t.append(wt)
        if has_dp:
            out_dp.append(w_dp)
        if has_mm:
            out_mm.append(w_mm)
        texts.append(wtxt)
        total_chars += len(wtxt) + 1

    if not out_xy:
        return None
    return (
        np.concatenate(out_xy, axis=0),
        np.concatenate(out_z, axis=0),
        np.concatenate(out_zv, axis=0),
        np.concatenate(out_t, axis=0),
        np.concatenate(out_dp, axis=0) if has_dp else None,
        np.concatenate(out_mm, axis=0) if has_mm else None,
        z_thresh,
        " ".join(texts),
    )


def _fill_barrel(ux, uy, ok):
    """Barrel angles of failed fits: straight line between good neighbours, as getProcessedLinePoints does in js/kinematics.js."""
    if ok.all() or not ok.any():
        return ux, uy
    i = np.arange(len(ux))
    return np.interp(i, i[ok], ux[ok]), np.interp(i, i[ok], uy[ok])


def _deskew(xy):
    """Same levelling (at most 15 degrees) that the browser applies before one-camera features (deskewLines, on by default)."""
    x, y = xy[:, 0].astype(np.float64), xy[:, 1].astype(np.float64)
    dx = x - x.mean()
    sxx = float((dx * dx).sum())
    if len(x) >= 12 and np.ptp(x) >= 0.14 and sxx >= 1e-6:
        cap = math.tan(math.radians(15.0))
        y = y - float(np.clip((dx * (y - y.mean())).sum() / sxx, -cap, cap)) * dx
    return np.stack([x, y], axis=1).astype(np.float32)


def _cam1_as_raw(sample):
    """Camera 1 of a two-camera sample in the `rawLines` layout. Reads stereoRawLines[].cam1 and
    clips multi-line +-250 ms carriage-return padding to each line's own stereo time window."""
    w = float((((sample.get("captureMeta") or {}).get("cam1") or {}).get("width")) or ((sample.get("stereoCalib") or {}).get("cam1") or {}).get("w") or 1280)
    dt0 = float((sample.get("stereoCalib") or {}).get("dt0Ms", 0.0))
    raw_segs = sample.get("stereoRawLines") or []
    rec_lines = sample.get("lines") or []
    multi = len(raw_segs) > 1
    out = []
    for idx, seg in enumerate(raw_segs):
        c1 = seg.get("cam1") or []
        t_lo, t_hi = -1e18, 1e18
        if multi and idx < len(rec_lines):
            own = [p for p in rec_lines[idx] if isinstance(p, dict) and not p.get("gap") and np.isfinite(p.get("t", np.nan))]
            if len(own) >= 2:
                t_lo = float(own[0]["t"]) - dt0 - 25.0
                t_hi = float(own[-1]["t"]) - dt0 + 25.0
        rows = []
        for p in c1:
            t_val = float(p.get("t", 0.0))
            if multi and (t_val < t_lo or t_val > t_hi):
                continue
            if not p.get("v"):
                rows.append({"gap": True, "t": t_val})
                continue
            rows.append({"tx": p["x"] / w, "ty": p["y"] / w, "ux": p["ux"], "uy": p["uy"], "t": t_val, "gap": False, "av": p.get("av", 1) != 0})
        out.append(rows)
    return out


def _cam1_pose(sample):
    """(invertY, yGain) of camera 1. Two-camera mode ignores the page-pose switch, so it may be set wrongly: ask the calibration."""
    flat, gain = bool(sample.get("invertY", False)), float(sample.get("yGain", 1.41))
    ey = (sample.get("stereoCalib") or {}).get("ey")
    if ey and len(ey) == 3 and abs(ey[1]) > 0.1 and (ey[1] < 0) != flat:
        flat = ey[1] < 0
        gain = 2.37 if flat else 1.41           # the browser's own values for the two poses
    return flat, gain


def _raw_to_lever0_page(raw_pts, mirror_x=True, invert_y=False, y_gain=1.41, aspect=0.5625):
    valid = [p for p in raw_pts if not p.get("gap") and np.isfinite(p.get("tx", np.nan)) and np.isfinite(p.get("ty", np.nan))]
    if len(valid) < 10:
        return None
    tx = np.asarray([float(p["tx"]) for p in valid], dtype=np.float64)
    ty = np.asarray([float(p["ty"]) for p in valid], dtype=np.float64)
    ux = np.asarray([float(p.get("ux", 0.0)) for p in valid], dtype=np.float64)
    uy = np.asarray([float(p.get("uy", 1.0)) for p in valid], dtype=np.float64)
    ux, uy = _fill_barrel(ux, uy, np.asarray([p.get("av", True) is not False for p in valid]))
    un = np.maximum(1e-9, np.hypot(ux, uy))
    ux, uy = ux / un, uy / un
    t0 = float(valid[0].get("t", 0.0))
    t_sec = np.asarray([(float(p.get("t", t0)) - t0) / 1000.0 for p in valid], dtype=np.float32)
    x = (1.0 - tx) if mirror_x else tx
    ux = (-ux) if mirror_x else ux
    y = (aspect - ty) if invert_y else ty
    uy = (-uy) if invert_y else uy
    y = aspect * 0.5 + (y - aspect * 0.5) * y_gain
    xy = _deskew(np.stack([x, y], axis=1))
    sh = np.stack([ux, uy], axis=1).astype(np.float32)
    pd = np.ones(len(valid), dtype=np.float32)
    return xy, t_sec, sh, pd


def is_letter_sheet(obj):
    """Rows of single letters from the letter sheet. They are not sentences: normal tuning and the held-out score leave them out."""
    if str(obj.get("set") or "") == "letters":
        return True
    words = normalize_target_text(str(obj.get("text", ""))).split()      # also without the marker (older server, hand-made file)
    return len(words) >= 5 and sum(len(w) == 1 for w in words) >= 0.8 * len(words)


def slipped(obj):
    """The app marks a take when the two cameras stopped agreeing. Its path is wrong, so tuning on it teaches errors."""
    return any(bool(k.get("offTrack")) for k in (obj.get("captureMeta") or {}).get("takes") or [])


def sample_day(obj, fname: str) -> str:
    saved = str(obj.get("savedAt") or "")
    try:                                          # savedAt is UTC: an evening in New York is already the next day there, so use this Mac's own calendar day
        return datetime.fromisoformat(saved.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d")
    except ValueError:
        pass
    import re as _re
    m = _re.search(r"(\d{4}-\d{2}-\d{2})", str(fname))
    return m.group(1) if m else "unknown"


def sample_session(obj, fname: str) -> str:
    if obj.get("session") or obj.get("sessionId"):
        return str(obj.get("session") or obj.get("sessionId"))
    cal_id = ((obj.get("captureMeta") or {}).get("calibration") or {}).get("id")
    return str(cal_id) if cal_id else sample_day(obj, fname)


def _stitch_wrapped_lines(rec_lines, z_thresh: float = 1.0, is_stereo: bool = True, is_raw: bool = False, mirror_x: bool = True):
    """Baseline-center and concatenate multiple sub-lines horizontally into one continuous line
    when a single-line prompt was accidentally split across rows, preventing raw carriage-return
    overlay/teleportation in CTC training."""
    if not rec_lines:
        return []
    if len(rec_lines) == 1:
        return rec_lines[0]

    xk = "xMm" if is_stereo else ("tx" if is_raw else "x")
    yk = "yMm" if is_stereo else ("ty" if is_raw else "y")
    x_dir = -1.0 if (is_raw and mirror_x) else 1.0
    min_h = 4.0 if is_stereo else 0.015

    stitched = []
    cur_x_edge = None
    cur_h = min_h
    cur_t_end = None

    for ln in rec_lines:
        valid = [
            p for p in ln
            if isinstance(p, dict)
            and not p.get("gap")
            and np.isfinite(p.get(xk, np.nan))
            and np.isfinite(p.get(yk, np.nan))
        ]
        if len(valid) < 4:
            continue

        xs = np.asarray([float(p[xk]) * x_dir for p in valid], dtype=np.float64)
        ys = np.asarray([float(p[yk]) for p in valid], dtype=np.float64)
        if is_stereo:
            down_ys = [
                float(p[yk]) for p in valid
                if p.get("zValid", True) and float(p.get("zMm", 0.0)) < z_thresh
            ]
            y_ref = np.asarray(down_ys if len(down_ys) >= 4 else ys, dtype=np.float64)
        else:
            y_ref = ys

        y_med = float(np.median(y_ref))
        h_est = max(min_h, float(np.percentile(y_ref, 90) - np.percentile(y_ref, 10)))
        x_lo = float(xs.min())
        x_hi = float(xs.max())
        t_first = float(valid[0].get("t", 0.0))

        if cur_x_edge is None:
            x_shift = 0.0
            t_shift = 0.0
        else:
            gap_x = 1.2 * max(cur_h, h_est)
            x_shift = (cur_x_edge + gap_x) - x_lo
            t_shift = (cur_t_end + 80.0) - t_first
            # Insert clean air-lift bridge between stitched sub-lines
            prev_p = stitched[-1]
            bridge = dict(prev_p)
            bridge[xk] = float(prev_p[xk]) + 0.5 * gap_x * x_dir
            bridge[yk] = 0.0
            if is_stereo:
                bridge["x"] = bridge["xMm"] / 180.0
                bridge["y"] = 0.0
                bridge["zMm"] = max(3.5, z_thresh + 2.5)
                bridge["zValid"] = True
            bridge["penDown"] = False
            bridge["gap"] = False
            bridge["t"] = cur_t_end + 40.0
            stitched.append(bridge)

        for p in valid:
            cp = dict(p)
            new_x = (float(p[xk]) * x_dir + x_shift) * x_dir
            new_y = float(p[yk]) - y_med
            cp[xk] = new_x
            cp[yk] = new_y
            if is_stereo:
                cp["x"] = new_x / 180.0
                cp["y"] = new_y / 180.0
            cp["t"] = float(p.get("t", t_first)) + t_shift
            cp["gap"] = False
            stitched.append(cp)

        cur_x_edge = x_hi + x_shift
        cur_h = h_est
        cur_t_end = float(stitched[-1]["t"])

    return stitched


def load_personal_stereo_lines(src_dir: Path = PERSONAL_DIR, meta_out: dict | None = None):
    """Load recorded dual-camera Stereo 3D metric lines:
    (xy_mm, z_mm, z_valid, t_sec, d_page_or_None, miss_mm_or_None, z_thresh, norm_text, fkey).
    """
    if not src_dir.exists():
        return []
    out = []
    for f in sorted(src_dir.glob("*.json")):
        try:
            obj = _safe_load_json(f)
            if obj is None or obj.get("source") != "stereo-3d" or is_letter_sheet(obj) or slipped(obj):
                continue
            fkey = str(f.resolve())
            if meta_out is not None:
                meta_out[fkey] = {"day": sample_day(obj, f.name), "session": sample_session(obj, f.name), "holdout": bool(obj.get("holdout") or obj.get("split") == "holdout"), "name": f.name}
            text_lines = [ln.strip() for ln in str(obj.get("text", "")).splitlines() if ln.strip()]
            rec_lines = obj.get("lines") or []
            if not text_lines or not rec_lines:
                continue
            z_thresh = float((obj.get("stereoCalib") or {}).get("zThreshMm", 1.0))
            if len(text_lines) == len(rec_lines):
                pairs = list(zip(text_lines, rec_lines))
            else:
                pairs = [(" ".join(text_lines), _stitch_wrapped_lines(rec_lines, z_thresh=z_thresh, is_stereo=True))]
            for raw_txt, pts in pairs:
                norm = normalize_target_text(raw_txt)
                if len(norm) < 2:
                    continue
                valid = [
                    p for p in pts
                    if not p.get("gap")
                    and np.isfinite(p.get("xMm", np.nan))
                    and np.isfinite(p.get("yMm", np.nan))
                ]
                if len(valid) < 10:
                    continue
                xy = np.asarray([[float(p["xMm"]), float(p["yMm"])] for p in valid], dtype=np.float64)
                z = np.asarray([float(p.get("zMm", 0.0)) for p in valid], dtype=np.float64)
                zv = np.asarray([1.0 if p.get("zValid", True) else 0.0 for p in valid], dtype=np.float64)
                t0 = float(valid[0].get("t", 0.0))
                t_sec = np.asarray([(float(p.get("t", t0)) - t0) / 1000.0 for p in valid], dtype=np.float64)
                has_dp = any("dxPage" in p and "dyPage" in p and "dzPage" in p for p in valid)
                dp = (
                    np.asarray(
                        [[float(p.get("dxPage", 0.0)), float(p.get("dyPage", 0.0)), float(p.get("dzPage", -1.0))] for p in valid],
                        dtype=np.float64,
                    )
                    if has_dp
                    else None
                )
                has_mm = any("missMm" in p for p in valid)
                mm = (
                    np.asarray([float(p.get("missMm", 0.5)) for p in valid], dtype=np.float64)
                    if has_mm
                    else None
                )
                out.append((xy, z, zv, t_sec, dp, mm, z_thresh, norm, fkey))
        except Exception:
            continue
    return out


def load_personal_lines(prefer_raw_lever0: bool = False, src_dir: Path = PERSONAL_DIR, meta_out: dict | None = None):
    """Load monocular recorded (xy, t_sec, shaft_u, pd, norm_text, fkey, y_gain, flat) line samples."""
    if not src_dir.exists():
        return []
    out = []
    for f in sorted(src_dir.glob("*.json")):
        try:
            obj = _safe_load_json(f)
            if obj is None or is_letter_sheet(obj) or slipped(obj):
                continue
            fkey = str(f.resolve())
            if meta_out is not None:
                meta_out[fkey] = {"day": sample_day(obj, f.name), "session": sample_session(obj, f.name), "holdout": bool(obj.get("holdout") or obj.get("split") == "holdout"), "name": f.name}
            text_lines = [ln.strip() for ln in str(obj.get("text", "")).splitlines() if ln.strip()]
            two_cam = obj.get("source") == "stereo-3d"
            if two_cam and not prefer_raw_lever0:
                continue                         # `lines` are metric nib paths, not what the old one-camera models read
            raw_lines = _cam1_as_raw(obj) if two_cam else (obj.get("rawLines") or [])
            rec_lines = obj.get("lines") or []
            use_raw = prefer_raw_lever0 and len(raw_lines) > 0
            if two_cam and not use_raw:
                print(f"Skipped {f.name}: two-camera sample without raw camera 1 track")
                continue
            src_lines = raw_lines if use_raw else rec_lines
            if not text_lines or not src_lines:
                continue
            flat, y_gain = _cam1_pose(obj)
            mirror_x = bool(obj.get("mirrorX", True))
            if len(text_lines) == len(src_lines):
                pairs = list(zip(text_lines, src_lines))
            else:
                pairs = [(" ".join(text_lines), _stitch_wrapped_lines(src_lines, is_stereo=False, is_raw=use_raw, mirror_x=mirror_x))]
            for raw_txt, pts in pairs:
                norm = normalize_target_text(raw_txt)
                if len(norm) < 2:
                    continue
                if use_raw:
                    conv = _raw_to_lever0_page(pts, mirror_x=mirror_x, invert_y=flat, y_gain=y_gain)
                    if conv is None:
                        continue
                    xy, t_sec, shaft_u, pd = conv
                else:
                    valid = [p for p in pts if not p.get("gap") and np.isfinite(p.get("x", np.nan)) and np.isfinite(p.get("y", np.nan))]
                    if len(valid) < 10:
                        continue
                    xy = np.asarray([[float(p["x"]), float(p["y"])] for p in valid], dtype=np.float32)
                    has_u = any("ux" in p and "uy" in p for p in valid)
                    shaft_u = (
                        np.asarray([[float(p.get("ux", 0.0)), float(p.get("uy", 1.0))] for p in valid], dtype=np.float32)
                        if has_u
                        else None
                    )
                    t0 = float(valid[0].get("t", 0.0))
                    t_sec = np.asarray([(float(p.get("t", t0)) - t0) / 1000.0 for p in valid], dtype=np.float32)
                    pd = np.asarray([1.0 if p.get("penDown", True) else 0.0 for p in valid], dtype=np.float32)
                out.append((xy, t_sec, shaft_u, pd, norm, fkey, y_gain, flat))
        except Exception:
            continue
    return out


def saved_eval_texts(src_dir: Path = PERSONAL_DIR):
    """Texts of samples that the recording deck marked as its sealed test prompts."""
    out = set()
    if not src_dir.exists():
        return out
    for f in src_dir.glob("*.json"):
        obj = _safe_load_json(f)
        if obj is not None and obj.get("promptSplit") == "eval" and not is_letter_sheet(obj):
            out.add(normalize_target_text(str(obj.get("text", ""))))
    return out


def chance_better(before, after, sessions=None, draws=4000):
    """Share of resamples (session-grouped cluster bootstrap when >= 3 sessions, else line-level)
    in which the tuned model makes fewer character errors on the same held-out lines."""
    b, a = np.asarray(before, float), np.asarray(after, float)
    rng = np.random.default_rng(0)
    if sessions is not None and len(sessions) == len(b):
        by_s = {}
        for idx, s in enumerate(sessions):
            by_s.setdefault(s, []).append(idx)
        groups = list(by_s.values())
        if len(groups) >= 3:
            g_diff = np.array([(a[g] - b[g]).sum() for g in groups], dtype=float)
            pick = rng.integers(len(g_diff), size=(draws, len(g_diff)))
            d = g_diff[pick].sum(1)
            return float((d < 0).mean() + 0.5 * (d == 0).mean())
    pick = rng.integers(len(b), size=(draws, len(b)))
    d = (a - b)[pick].sum(1)
    return float((d < 0).mean() + 0.5 * (d == 0).mean())


class ReplayStreamPool:
    """Asynchronous multi-writer replay backed by a single lightweight `loader_v4.Stream` subprocess
    (no torch import in worker; runs CPU physics concurrently while MPS executes, avoiding main-thread
    starvation across epochs and --folds 5, while keeping RAM strictly bounded < 150 MB).
    """

    def __init__(self, sim_name: str, seed: int = 99, frames: int = 4096, min_batch: int = 4):
        self.sim_name = sim_name
        self._stream = loader_v4.Stream(sim_name, "loader_v4", seed=seed, frames=frames, workers=1, min_batch=min_batch)
        self._buf: collections.deque = collections.deque()
        self._closed = False

    def pop_sample(self, rng: np.random.Generator | None = None):
        if self._closed:
            return None
        if not self._buf:
            x, lens, pen_half, tg, tl = self._stream.next()
            off = 0
            for i in range(len(lens)):
                L = int(lens[i])
                t_len = int(tl[i])
                out_len = (L + 1) // 2
                f_i = np.ascontiguousarray(x[i, :L], dtype=np.float32)
                p_i = np.ascontiguousarray(pen_half[i, :out_len], dtype=np.float32)
                tg_i = np.ascontiguousarray(tg[off : off + t_len], dtype=np.int64)
                off += t_len
                if t_len > 0 and out_len > t_len + 1 and np.isfinite(f_i).all():
                    self._buf.append((f_i, p_i, tg_i, ""))
            if not self._buf:
                return None
        return self._buf.popleft()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._buf.clear()
        for p in getattr(self._stream, "procs", []):
            try:
                p.terminate()
            except Exception:
                pass
        for p in getattr(self._stream, "procs", []):
            try:
                p.wait(timeout=2.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def __del__(self):
        self.close()


class CachedReplayPool:
    """Bounded in-memory pre-sampled replay pool (fallback for legacy v2/v3 models, capped strictly < 120 MB)."""

    def __init__(self, gen, in_features: int, max_samples: int = 512, max_bytes: int = 110 * 1024 * 1024, seed: int = 99):
        self.gen = gen
        self.in_features = in_features
        self.max_samples = max_samples
        self.max_bytes = max_bytes
        self.items: list = []
        self.total_bytes = 0
        self.refresh(seed)

    def refresh(self, seed: int):
        rng = np.random.default_rng(seed)
        self.items.clear()
        self.total_bytes = 0
        attempts = 0
        while len(self.items) < self.max_samples and attempts < self.max_samples * 4:
            attempts += 1
            sample = self.gen.sample(rng)
            if sample is None:
                continue
            draw, text = sample
            if self.in_features >= 11:
                feats, _ = sample_to_v3_features(draw, rng, mode="train", step_ratio=0.19, max_steps=288)
            else:
                feats, _ = sample_to_v2_features(draw, rng, mode="train", step_ratio=0.19, max_steps=288)
            if feats is None:
                continue
            target_ids = encode_text(text)
            out_len = (len(feats) + 1) // 2
            if not target_ids or out_len <= len(target_ids) + 1 or not np.isfinite(feats).all():
                continue
            f_arr = np.ascontiguousarray(feats, dtype=np.float32)
            p_arr = np.full(out_len, -1.0, dtype=np.float32)
            t_arr = np.asarray(target_ids, dtype=np.int64)
            nbytes = f_arr.nbytes + p_arr.nbytes + t_arr.nbytes
            if self.total_bytes + nbytes > self.max_bytes:
                break
            self.items.append((f_arr, p_arr, t_arr, text))
            self.total_bytes += nbytes

    def pop_sample(self, rng: np.random.Generator):
        if not self.items:
            return None
        return self.items[int(rng.integers(0, len(self.items)))]

    def close(self):
        self.items.clear()
        self.total_bytes = 0


def snap_bucket_width(raw_max_t: int, max_steps: int) -> int:
    """Snap batch length to the smallest fixed bucket width in `loader_v4.widths(max_steps)`
    (clamped to `max_steps`, even) so MPS compiles at most 4 fixed Metal shader graphs."""
    cap = max(2, int(max_steps) - (int(max_steps) % 2))
    buckets = sorted({max(2, min(cap, int(w) - (int(w) % 2))) for w in loader_v4.widths(cap)})
    for w in buckets:
        if w >= raw_max_t:
            return w
    return buckets[-1]


def evaluate_personal_gate(
    *,
    refit_all: bool,
    cv_better: float | None,
    p_better: float,
    has_cross_day: bool,
    xd_gate_n: int = 0,
    xd_better: float | None = None,
    xd_pre_b: float | None = None,
    xd_post_b: float | None = None,
) -> tuple[bool, bool, str]:
    """Decide `(passed_personal, xd_degraded, reason)` for personal fine-tuning acceptance.

    Rules:
      - When `has_cross_day` is True:
          * If `xd_gate_n >= 3`: cross-day gate requires `xd_better >= 0.90`.
          * If `1 <= xd_gate_n < 3`: cross-day gate requires `xd_post_b <= xd_pre_b + 0.5`.
      - Under `--refit-all` with `cv_better is None` and `has_cross_day`: MUST check the cross-day gate
        (never bypass with `True`).
      - Even when same-day `cv_better` or `val_items` passed, if cross-day has `>= 5` lines and degrades
        cross-day CER by `> 1.0` pt (`xd_better < 0.25`), fail `passed_personal` cleanly!
    """
    xd_passed = False
    xd_degraded = False
    if has_cross_day and xd_gate_n > 0:
        if xd_gate_n >= 3:
            xd_passed = (xd_better is not None) and (xd_better >= 0.90)
        elif xd_pre_b is not None and xd_post_b is not None:
            xd_passed = xd_post_b <= xd_pre_b + 0.5
        if (
            xd_gate_n >= 5
            and xd_pre_b is not None
            and xd_post_b is not None
            and (xd_post_b - xd_pre_b) > 1.0
            and xd_better is not None
            and xd_better < 0.25
        ):
            xd_degraded = True

    if refit_all and cv_better is None:
        if has_cross_day:
            if xd_degraded:
                return False, True, "cross_day_degraded"
            return xd_passed, False, ("cross_day_pass" if xd_passed else "cross_day_fail")
        return True, False, "refit_all_no_cross_day"

    same_day_pass = p_better >= 0.90
    if xd_degraded:
        return False, True, "cross_day_veto"
    return same_day_pass, False, ("same_day_pass" if same_day_pass else "same_day_fail")


class StereoPersonalFineTuneDataset(Dataset):
    """50% personal (25% full clips + 25% CTC word-remixed sentences) / 50% full multi-writer replay."""

    def __init__(
        self,
        personal_items,
        word_bank,
        replay_gen,
        in_features: int = F_STEREO,
        max_steps: int = MAX_STEPS_STEREO,
        samples_per_epoch: int = 800,
        seed: int = 99,
    ):
        self.personal = personal_items
        self.word_bank = word_bank
        self.replay_gen = replay_gen
        self.in_features = in_features
        self.max_steps = max_steps
        self.n = samples_per_epoch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + self.epoch * 10007 + idx)
        use_18 = self.in_features >= F_STEREO_V5
        r = rng.random()

        if r < 0.50 or self.replay_gen is None:
            # 25% full personal clip, 25% CTC-aligned remixed personal words (if word bank ready)
            if self.word_bank and len(self.word_bank) >= 12 and r >= 0.25:
                stitched = stitch_personal_stereo_words(self.word_bank, rng, n_words=int(rng.integers(2, 5)))
                if stitched is None:
                    return None
                xy, z, zv, t_sec, dp, mm, z_thresh, text = stitched
            else:
                xy, z, zv, t_sec, dp, mm, z_thresh, text, _ = self.personal[int(rng.integers(0, len(self.personal)))]
                xy, z, zv, t_sec = xy.copy(), z.copy(), zv.copy(), t_sec.copy()
                dp = dp.copy() if dp is not None else None
                mm = mm.copy() if mm is not None else None

            N = len(xy)
            if N < 10:
                return None

            # 1. Center + affine (scale, shear, ±4° rotation) + mild baseline wave
            cx, cy = float(xy[:, 0].mean()), float(np.median(xy[:, 1]))
            xy[:, 0] -= cx
            xy[:, 1] -= cy
            shear = float(rng.uniform(-0.14, 0.14))
            sx = float(rng.uniform(0.88, 1.14))
            sy = float(rng.uniform(0.88, 1.14))
            rot = math.radians(float(rng.uniform(-4.0, 4.0)))
            cr, sr = math.cos(rot), math.sin(rot)
            x0 = xy[:, 0] * sx + xy[:, 1] * shear
            y0 = xy[:, 1] * sy
            xy[:, 0] = x0 * cr - y0 * sr
            xy[:, 1] = x0 * sr + y0 * cr
            if dp is not None:
                dx0, dy0 = dp[:, 0].copy(), dp[:, 1].copy()
                dp[:, 0] = dx0 * cr - dy0 * sr
                dp[:, 1] = dx0 * sr + dy0 * cr
            if rng.random() < 0.50:
                u = np.linspace(0.0, 1.0, N)
                h_est = max(3.0, float(np.percentile(xy[:, 1], 90) - np.percentile(xy[:, 1], 10)))
                xy[:, 1] += h_est * float(rng.uniform(-0.10, 0.10)) * np.sin(np.pi * u)

            # 2. Paper-plane Z tilt (±0.5°) + Z scale/bias + sensor noise
            if rng.random() < 0.65:
                tx_ang = math.tan(math.radians(float(rng.uniform(-0.50, 0.50))))
                ty_ang = math.tan(math.radians(float(rng.uniform(-0.50, 0.50))))
                z = z + xy[:, 0] * tx_ang + xy[:, 1] * ty_ang + float(rng.uniform(-0.25, 0.25))
            xy += rng.normal(0.0, float(rng.uniform(0.0, 0.28)), size=xy.shape)
            z = z * float(rng.uniform(0.88, 1.14)) + rng.normal(0.0, float(rng.uniform(0.0, 0.18)), size=z.shape)

            # 3. Global + mild local monotonic tempo warp (0.75x - 1.35x)
            if rng.random() < 0.70 and N >= 4:
                dt = np.maximum(1e-3, np.diff(t_sec))
                dt = dt * float(rng.uniform(0.75, 1.35)) * np.exp(rng.normal(0.0, 0.06, len(dt)))
                t_sec = np.concatenate([[0.0], np.cumsum(dt)])

            # 4. Random 1-camera occlusion fallback spans (p=0.35) matching sim_stereo
            if rng.random() < 0.35 and N > 24:
                for _ in range(int(rng.integers(1, 3))):
                    sp = int(rng.integers(4, min(17, max(5, N // 5))))
                    s0 = int(rng.integers(2, max(3, N - sp - 2)))
                    zv[s0 : s0 + sp] = 0.0
                    z[s0 : s0 + sp] = 0.0
                    arc = np.sin(np.linspace(0.0, np.pi, sp))
                    xy[s0 : s0 + sp, 0] += arc * float(rng.normal(0.0, 0.65))
                    xy[s0 : s0 + sp, 1] += arc * float(rng.normal(0.0, 0.65))
                    if mm is not None:
                        mm[s0 : s0 + sp] = 6.0

            z = np.where(zv > 0.5, z, 0.0)
            zt = float(np.clip(z_thresh + rng.uniform(-0.22, 0.22), 0.70, 2.2))

            if use_18:
                res = extract_stereo_18ch(
                    xy, z, t_sec, d_page=dp, miss_mm=mm, z_valid=zv, z_thresh_mm=zt, max_steps=self.max_steps, return_clock=True
                )
            else:
                res = extract_stereo_12ch(
                    xy, z, t_sec, z_valid=zv, z_thresh_mm=zt, max_steps=self.max_steps, return_clock=True
                )
            if res[0] is None:
                return None
            feats, cum, g = res
            # Real stereo pen-down target (ignore 1-cam fallback frames with -1!)
            rz = np.interp(g, cum, z)
            rzv = np.interp(g, cum, zv)
            pen_t = np.where(rzv > 0.5, (rz < zt).astype(np.float32), -1.0).astype(np.float32)
            feats = apply_spec_augment(feats, rng)
        else:
            # Full multi-writer general handwriting replay (async ReplayStreamPool preferred; sync fallback if raw Generator)
            if hasattr(self.replay_gen, "pop_sample"):
                popped = self.replay_gen.pop_sample(rng)
                if popped is None:
                    return None
                feats, pen_half, tg_arr, text = popped
                return (
                    torch.from_numpy(feats),
                    torch.from_numpy(pen_half),
                    torch.from_numpy(tg_arr),
                    text,
                )
            sample = self.replay_gen.sample(rng)
            if sample is None:
                return None
            draw, text = sample
            res = REPLAY_STEREO.train_sample(draw, rng) if use_18 else sim_stereo.train_sample(draw, rng)
            if res is None:
                return None
            feats, pen_t = res

        target_ids = encode_text(text)
        out_len = (len(feats) + 1) // 2
        if len(target_ids) == 0 or out_len <= len(target_ids) + 1 or not np.isfinite(feats).all():
            return None
        return (
            torch.from_numpy(feats),
            torch.from_numpy(pen_t[::2].astype(np.float32)),
            torch.tensor(target_ids, dtype=torch.long),
            text,
        )


class PersonalFineTuneDataset(Dataset):
    def __init__(self, personal_items, replay_gen, in_features: int = 19, samples_per_epoch: int = 800, seed: int = 99):
        self.personal = personal_items
        self.replay_gen = replay_gen
        self.in_features = in_features
        self.n = samples_per_epoch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + self.epoch * 10007 + idx)
        if rng.random() < 0.55 or self.replay_gen is None:
            xy, t_sec, shaft_u, pen_down, text, _, y_gain, flat = self.personal[int(rng.integers(0, len(self.personal)))]
            xy = xy.copy()
            t_sec = t_sec.copy()
            q10, q90 = np.percentile(xy[:, 1], [10, 90])
            H = max(1e-4, float(q90 - q10))
            cx, cy = float(xy[:, 0].mean()), float(np.median(xy[:, 1]))
            xy[:, 0] -= cx
            xy[:, 1] -= cy
            shear = float(rng.uniform(-0.10, 0.10))
            sx = float(rng.uniform(0.90, 1.10))
            sy = float(rng.uniform(0.90, 1.10))
            xy[:, 0] = xy[:, 0] * sx + xy[:, 1] * shear
            xy[:, 1] = xy[:, 1] * sy
            if shaft_u is not None:
                shaft_u = np.stack([shaft_u[:, 0] * sx + shaft_u[:, 1] * shear, shaft_u[:, 1] * sy], axis=1)
                shaft_u = (shaft_u / np.maximum(1e-6, np.linalg.norm(shaft_u, axis=1, keepdims=True))).astype(np.float32)
            xy += rng.normal(0.0, H * float(rng.uniform(0.0, 0.02)), size=xy.shape).astype(np.float32)
            # Global + mild local monotonic tempo warp (0.75x - 1.35x), matching StereoPersonalFineTuneDataset
            if rng.random() < 0.70 and len(t_sec) >= 4:
                dt = np.maximum(1e-3, np.diff(t_sec.astype(np.float64)))
                dt = dt * float(rng.uniform(0.75, 1.35)) * np.exp(rng.normal(0.0, 0.06, len(dt)))
                t_sec = np.concatenate([[0.0], np.cumsum(dt)]).astype(np.float32)
            if self.in_features >= 19:
                feats = extract_v4(xy, t_sec, shaft_u, y_gain=y_gain, max_steps=V4_STEPS, flat=flat)
            elif self.in_features >= 11:
                feats, _ = extract_11ch_features(xy, t_sec, shaft_u, pen_down, step_ratio=0.19, max_steps=288)
            else:
                feats, _ = extract_continuous_features(xy, t_sec, pen_down, step_ratio=0.19, max_steps=288)
            if feats is None:
                return None
            feats = apply_spec_augment(feats, rng)
        else:
            if hasattr(self.replay_gen, "pop_sample"):
                popped = self.replay_gen.pop_sample(rng)
                if popped is None:
                    return None
                feats, pen_half, tg_arr, text = popped
                return (
                    torch.from_numpy(feats),
                    torch.from_numpy(pen_half),
                    torch.from_numpy(tg_arr),
                    text,
                )
            sample = self.replay_gen.sample(rng)
            if sample is None:
                return None
            draw, text = sample
            if self.in_features >= 19:
                res = REPLAY_MONO.train_sample(draw, rng)
                feats = res[0] if res is not None else None
            elif self.in_features >= 11:
                feats, _ = sample_to_v3_features(draw, rng, mode="train", step_ratio=0.19, max_steps=288)
            else:
                feats, _ = sample_to_v2_features(draw, rng, mode="train", step_ratio=0.19, max_steps=288)
            if feats is None:
                return None

        target_ids = encode_text(text)
        out_len = (len(feats) + 1) // 2
        if len(target_ids) == 0 or out_len <= len(target_ids) + 1:
            return None
        pen_t = np.full(out_len, -1.0, dtype=np.float32)
        return torch.from_numpy(feats), torch.from_numpy(pen_t), torch.tensor(target_ids, dtype=torch.long), text


def collate(batch, max_steps: int | None = None):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    B = len(batch)
    F_dim = batch[0][0].shape[1]
    # v4/v5/v6 (12, 18, 19-ch) snap to 4 fixed loader_v4 bucket widths for fast MPS shader reuse; v3/v2 pad to 288
    if F_dim in (12, 18, 19):
        raw_max_t = max(f.shape[0] for f, _, _, _ in batch)
        cap_steps = max_steps if max_steps is not None else (
            MAX_STEPS_STEREO_V5 if F_dim == 18 else (MAX_STEPS_STEREO if F_dim == 12 else V4_STEPS)
        )
        max_t = snap_bucket_width(raw_max_t, cap_steps)
    else:
        max_t = 288
    out_t = max_t // 2
    feats = torch.zeros(B, max_t, F_dim, dtype=torch.float32)
    pens = torch.full((B, out_t), -1.0, dtype=torch.float32)
    feat_lens = torch.zeros(B, dtype=torch.long)
    targets = []
    target_lens = torch.zeros(B, dtype=torch.long)
    texts = []
    for i, (f, p, tgt, txt) in enumerate(batch):
        f_len = min(max_t, f.shape[0])
        feats[i, :f_len] = f[:f_len]
        p_len = min(out_t, len(p))
        pens[i, :p_len] = p[:p_len]
        feat_lens[i] = f_len
        targets.append(tgt)
        target_lens[i] = len(tgt)
        texts.append(txt)
    return feats, pens, feat_lens, torch.cat(targets, dim=0), target_lens, texts


def build_discriminative_groups(model, base_lr: float, is_v4: bool):
    """Split parameters into 3 groups: early conv/stem (1.0x), late conv (0.5x), attention tail & heads (0.1x)."""
    if not is_v4:
        return [{"params": list(model.parameters()), "lr": base_lr, "group_kind": "conv"}]
    early, late, tail = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("tail.") or name.startswith("ctc_head.") or name.startswith("pen_head.") or name.startswith("inter_head") or name.startswith("sc_projs."):
            tail.append(p)
        elif name.startswith("blocks.") and int(name.split(".")[1]) >= 8 or name.startswith("head_proj.") or name.startswith("interleave_layers."):
            late.append(p)
        else:
            early.append(p)
    groups = []
    if early:
        groups.append({"params": early, "lr": base_lr, "group_kind": "conv"})
    if late:
        groups.append({"params": late, "lr": base_lr * 0.5, "group_kind": "conv"})
    if tail:
        groups.append({"params": tail, "lr": base_lr * 0.1, "group_kind": "tail"})
    return groups


class FiLMNorm(nn.Module):
    """Zero-initialized Feature-wise Linear Modulation around a normalization layer.

    Computes ``(1 + gamma) * norm(x) + beta`` (preserving padding masks on ChannelLayerNorm)
    and folds algebraically into ``norm.(weight, bias)`` at export for 0.0 ms extra latency.
    """

    def __init__(self, norm: nn.Module):
        super().__init__()
        self.norm = norm
        if isinstance(norm, ChannelLayerNorm):
            ch = int(norm.ch)
            self.channel_first = True
            self.applies_mask = True
            self.accepts_mask = True
        elif isinstance(norm, nn.LayerNorm):
            ch = int(norm.normalized_shape[0])
            self.channel_first = False
            self.applies_mask = False
            self.accepts_mask = False
        elif isinstance(norm, nn.BatchNorm1d):
            ch = int(norm.num_features)
            self.channel_first = True
            self.applies_mask = False
            self.accepts_mask = hasattr(norm, "kind")
        else:
            raise TypeError(f"FiLMNorm does not support norm type {type(norm).__name__}")
        self.gamma = nn.Parameter(torch.zeros(ch, dtype=norm.weight.dtype, device=norm.weight.device))
        self.beta = nn.Parameter(torch.zeros(ch, dtype=norm.bias.dtype, device=norm.bias.device))

    def forward(self, x, mask=None):
        y = self.norm(x, mask) if self.accepts_mask else self.norm(x)
        if self.channel_first:
            out = y * (1.0 + self.gamma[None, :, None]) + self.beta[None, :, None]
        else:
            out = y * (1.0 + self.gamma) + self.beta
        if self.applies_mask and mask is not None:
            out = out * mask
        return out


def _set_child_module(parent: nn.Module, name: str, module: nn.Module):
    if isinstance(parent, (nn.ModuleList, nn.Sequential)):
        parent[int(name)] = module
    elif isinstance(parent, nn.ModuleDict):
        parent[name] = module
    else:
        setattr(parent, name, module)


def attach_film_adapters(model: nn.Module, include_stem: bool = False) -> dict:
    """Freeze all base weights and wrap every ChannelLayerNorm / nn.LayerNorm (/ affine BatchNorm1d)
    in a zero-initialized FiLMNorm adapter. Optionally also unfreezes ``stem.0`` conv (film+stem).
    """
    for p in model.parameters():
        p.requires_grad_(False)

    n_norms = 0
    film_params = 0

    def _wrap(module: nn.Module):
        nonlocal n_norms, film_params
        for name, child in list(module.named_children()):
            if isinstance(child, FiLMNorm):
                for p in child.norm.parameters():
                    p.requires_grad_(False)
                child.gamma.requires_grad_(True)
                child.beta.requires_grad_(True)
                n_norms += 1
                film_params += child.gamma.numel() + child.beta.numel()
            elif (
                isinstance(child, (ChannelLayerNorm, nn.LayerNorm, nn.BatchNorm1d))
                and getattr(child, "weight", None) is not None
                and getattr(child, "bias", None) is not None
            ):
                wrapped = FiLMNorm(child)
                _set_child_module(module, name, wrapped)
                n_norms += 1
                film_params += wrapped.gamma.numel() + wrapped.beta.numel()
            else:
                _wrap(child)

    _wrap(model)

    stem_params = 0
    if include_stem and hasattr(model, "stem") and len(model.stem) > 0:
        for p in model.stem[0].parameters():
            p.requires_grad_(True)
            stem_params += p.numel()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "n_norms": n_norms,
        "film_params": film_params,
        "stem_params": stem_params,
        "trainable_params": trainable_params,
        "total_params": total_params,
    }


@torch.no_grad()
def fold_film_into_base(model: nn.Module) -> nn.Module:
    """Algebraically fold every FiLMNorm (gamma, beta) into its wrapped norm's (weight, bias):
        new_weight = old_weight * (1 + gamma)
        new_bias   = old_bias   * (1 + gamma) + beta
    and unwrap back to the exact original architecture (zero extra ONNX ops / latency).
    """
    def _unwrap(module: nn.Module):
        for name, child in list(module.named_children()):
            if isinstance(child, FiLMNorm):
                norm = child.norm
                w64 = norm.weight.detach().to(torch.float64)
                b64 = norm.bias.detach().to(torch.float64)
                scale = 1.0 + child.gamma.detach().to(dtype=torch.float64, device=w64.device)
                shift = child.beta.detach().to(dtype=torch.float64, device=b64.device)
                norm.weight.copy_((w64 * scale).to(norm.weight.dtype))
                norm.bias.copy_((b64 * scale + shift).to(norm.bias.dtype))
                _set_child_module(module, name, norm)
            else:
                _unwrap(child)

    _unwrap(model)
    return model


def build_film_param_groups(model: nn.Module, lr: float, film_wd: float = 1e-2):
    """Parameter groups for FiLM adaptation: strong weight decay on (gamma, beta) toward identity (0),
    plus optional unfrozen stem.0 anchored toward theta_0 via L2-SP.
    """
    film_p, other_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".gamma") or name.endswith(".beta"):
            film_p.append(p)
        else:
            other_p.append(p)
    groups = []
    if film_p:
        groups.append({"params": film_p, "lr": lr, "weight_decay": film_wd, "group_kind": "film"})
    if other_p:
        groups.append({"params": other_p, "lr": lr * 0.5, "weight_decay": 0.0, "group_kind": "stem"})
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=None, help="learning rate (default: 3e-4 for full FT, 1e-3 for --adapter film/film+stem)")
    parser.add_argument("--adapter", choices=["none", "film", "film+stem"], default="none", help="parameter-efficient adaptation: none (full FT), film (zero-init FiLM on all norms, folded into ONNX at export), or film+stem (FiLM + unfrozen stem.0)")
    parser.add_argument("--folds", type=int, default=0, help="first cross-validate: K times, train without 1/K of the prompts and read those. Every line is then both used and tested")
    parser.add_argument("--score-only", action="store_true", help="read ALL personal lines with the base checkpoint (see --base-ckpt), train nothing, change nothing")
    parser.add_argument("--dry-run", action="store_true", help="report only: never touch models/")
    parser.add_argument("--base-ckpt", type=str, default="")
    parser.add_argument("--stereo", action="store_true", help="fine-tune the Dual-Camera Stereo 3D model (12-ch or 18-ch)")
    parser.add_argument("--mono", action="store_true", help="force monocular 19-ch model fine-tuning")
    parser.add_argument("--refit-all", action="store_true", help="train on ALL non-holdout personal clips (never trains on --holdout-day / --holdout-dir)")
    parser.add_argument("--data-dir", type=str, default="", help="folder of personal JSON samples (default: ml/data/personal/; pass e.g. ml/data/personal-retracked or session_tta output)")
    parser.add_argument("--holdout-day", type=str, default="", help="second-day test set YYYY-MM-DD (or 'latest') strictly excluded from training even under --refit-all")
    parser.add_argument("--holdout-dir", type=str, default="", help="optional directory of cross-day test samples never trained on (also auto-reads ml/data/personal_eval/ if present)")
    parser.add_argument("--force", action="store_true", help="install the model even if the acceptance gates did not pass")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else PERSONAL_DIR
    file_meta = {}
    stereo_items = load_personal_stereo_lines(data_dir, file_meta)
    default_stereo_ckpt = next(
        (p for p in [
            CKPT_DIR / "pentop_v6_stereo_best.pt",
            CKPT_DIR / "pentop_v5_stereo_best.pt",
            CKPT_DIR / "pentop_v4_stereo_best.pt",
        ] if p.exists()),
        CKPT_DIR / "pentop_v6_stereo_best.pt",
    )
    use_stereo = args.stereo or (not args.mono and len(stereo_items) >= (1 if args.score_only else 5) and default_stereo_ckpt.exists())

    sheets = off = 0
    if data_dir.exists():
        for _f in data_dir.glob("*.json"):
            _obj = _safe_load_json(_f)
            if _obj is None:
                continue
            if is_letter_sheet(_obj):
                sheets += 1
            elif slipped(_obj):
                off += 1
    if sheets:
        print(f"Left out {sheets} letter-sheet recordings: they are not used for tuning or for the held-out score.")
    if off:
        print(f"Left out {off} recordings in which the tracking slipped (the two cameras disagreed). Record those lines again.")

    if use_stereo:
        base_path = Path(args.base_ckpt) if args.base_ckpt else default_stereo_ckpt
        if not base_path.exists():
            print(f"Stereo base checkpoint not found at {base_path}. Train PenTop Stereo first!")
            sys.exit(1)
        ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
        is_v4 = True
        cfg = ckpt["config"]
        in_features = int(cfg["in_features"] if isinstance(cfg, dict) else cfg.in_features)
        hidden = int(cfg["hidden"] if isinstance(cfg, dict) else cfg.hidden)
        num_blocks = int(cfg["blocks"] if isinstance(cfg, dict) else cfg.blocks)
        max_steps = MAX_STEPS_STEREO_V5 if in_features >= F_STEREO_V5 else MAX_STEPS_STEREO
        items = stereo_items
        text_idx, fname_idx = 7, 8
    else:
        base_path = Path(args.base_ckpt) if args.base_ckpt else next(
            (p for p in [
                CKPT_DIR / "pentop_ctc_v4r_best.pt",
                CKPT_DIR / "pentop_ctc_v4_best.pt",
                CKPT_DIR / "pentop_ctc_v3_best.pt",
                CKPT_DIR / "pentop_ctc_v2_best.pt",
                CKPT_DIR / "pentop_ctc_best.pt",
            ] if p.exists()),
            CKPT_DIR / "pentop_ctc_v4_best.pt",
        )
        ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
        is_v4 = "config" in ckpt
        cfg = ckpt.get("config")
        in_features = int(cfg["in_features"] if isinstance(cfg, dict) else cfg.in_features) if is_v4 else int(ckpt.get("in_features", IN_FEATURES))
        hidden = int(cfg["hidden"] if isinstance(cfg, dict) else cfg.hidden) if is_v4 else int(ckpt.get("hidden", 224))
        num_blocks = int(cfg["blocks"] if isinstance(cfg, dict) else cfg.blocks) if is_v4 else int(ckpt.get("num_blocks", 10))
        max_steps = V4_STEPS if is_v4 else 288
        items = load_personal_lines(prefer_raw_lever0=is_v4, src_dir=data_dir, meta_out=file_meta)
        text_idx, fname_idx = 4, 5

    # Item 4: Strict second-day / external holdout set — NEVER trained on, even with --refit-all or --folds!
    all_days = sorted({file_meta.get(it[fname_idx], {}).get("day", "unknown") for it in items} - {"unknown"})
    holdout_day = ""
    if args.holdout_day:
        holdout_day = all_days[-1] if (args.holdout_day.lower() == "latest" and len(all_days) >= 2) else args.holdout_day
        if holdout_day not in all_days:           # never go on silently: every line would be trained on
            print(f"--holdout-day {args.holdout_day}: no such day. Recordings are from: {', '.join(all_days) or 'unknown days'}. Nothing was trained. Film on a second day, or leave this option out.")
            sys.exit(1)
    elif len(all_days) >= 2:
        print(f"Note: found recordings across {len(all_days)} days ({', '.join(all_days)}). Pass --holdout-day latest to keep {all_days[-1]} as a strict cross-day test set.")

    cross_day_items = []
    kept_items = []
    for it in items:
        m = file_meta.get(it[fname_idx], {})
        if m.get("holdout") or (holdout_day and m.get("day") == holdout_day):
            cross_day_items.append(it)
        else:
            kept_items.append(it)
    items = kept_items

    ext_dir = Path(args.holdout_dir) if args.holdout_dir else (ROOT / "data" / "personal_eval")
    if ext_dir.exists() and ext_dir.resolve() != data_dir.resolve():
        ext_loaded = (
            load_personal_stereo_lines(ext_dir, file_meta)
            if use_stereo
            else load_personal_lines(prefer_raw_lever0=is_v4, src_dir=ext_dir, meta_out=file_meta)
        )
        cross_day_items.extend(ext_loaded)
    if cross_day_items:
        print(f"Strict cross-day holdout: {len(cross_day_items)} lines (NEVER trained on, even with --refit-all / --folds).")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "mps":
        torch.mps.set_per_process_memory_fraction(0.6)

    if is_v4:
        model = PenTopV4(ckpt["config"]).to(device)
    else:
        model = PenTopCTCNet(in_features=in_features, num_classes=NUM_CLASSES, hidden=hidden, num_blocks=num_blocks).to(device)
    model.load_state_dict(ckpt["model_state"])

    lexicon = WordLexicon(LEXICON_PATH) if LEXICON_PATH.exists() else None
    # Load compact 60-line base dev gate set (checks we don't forget general English!)
    base_dev_rows = []
    if (loader_v4.PACKED / "index.pkl").exists():
        with open(loader_v4.PACKED / "index.pkl", "rb") as _fp:
            dev_sets = pickle.load(_fp)["dev"]
        base_dev_rows = [("", t, d) for t, d in list(dev_sets["everyday_stitched"][:35]) + list(dev_sets["penpal"][:25])]
        del dev_sets
    if not base_dev_rows and not args.score_only:
        print("Warning: no general dev lines found, so damage to general reading cannot be checked. The model will not be installed without --force.")

    meta_p = ROOT.parent / "models" / ("pentop-v4-stereo-meta.json" if use_stereo else "pentop-ctc-meta.json")
    meta_obj = (_safe_load_json(meta_p) or {}) if meta_p.exists() else {}
    dec_opts = meta_obj.get("decoder") or {}

    val_items = []

    @torch.no_grad()
    def eval_personal(eval_net, lines=None, per_line=None, per_sess=None):
        eval_net.eval()
        refs, hyps, bhyps, scored_sess = [], [], [], []
        for it in (val_items if lines is None else lines):
            if use_stereo:
                xy, z, zv, t_sec, dp, mm, z_thresh, text, fname = it
                if in_features >= F_STEREO_V5:
                    feats = extract_stereo_18ch(xy, z, t_sec, d_page=dp, miss_mm=mm, z_valid=zv, z_thresh_mm=z_thresh, max_steps=max_steps)
                else:
                    feats = extract_stereo_12ch(xy, z, t_sec, z_valid=zv, z_thresh_mm=z_thresh, max_steps=max_steps)
            else:
                xy, t_sec, shaft_u, pen_down, text, fname, y_gain, flat = it
                if is_v4:
                    feats = extract_v4(xy, t_sec, shaft_u, y_gain=y_gain, max_steps=V4_STEPS, flat=flat)
                elif in_features >= 11:
                    feats, _ = extract_11ch_features(xy, t_sec, shaft_u, pen_down, step_ratio=0.19, max_steps=288)
                else:
                    feats, _ = extract_continuous_features(xy, t_sec, pen_down, step_ratio=0.19, max_steps=288)
            if feats is None:
                continue
            if is_v4:
                x = torch.from_numpy(feats).unsqueeze(0).to(device)
                lp = eval_net(x, torch.tensor([len(feats)], device=device))[0]
            else:
                x = torch.zeros(1, 288, feats.shape[1])
                x[0, : len(feats)] = torch.from_numpy(feats)
                lp, _ = eval_net(x.to(device))
            lp_np = lp[0, : (len(feats) + 1) // 2].cpu().numpy()
            refs.append(text)
            scored_sess.append(file_meta.get(fname, {}).get("session", "s0"))
            hyps.append(greedy_ctc_decode(lp_np))
            if lexicon:
                bhyps.append(ctc_prefix_beam_search(lp_np, lexicon=lexicon, **dec_opts))
        if per_line is not None:
            per_line.extend((t, levenshtein(t, h.strip())) for t, h in zip(refs, bhyps or hyps))
        if per_sess is not None:
            per_sess.extend(scored_sess)
        g_cer, g_wer = compute_cer_wer(refs, hyps)
        b_cer, b_wer = compute_cer_wer(refs, bhyps) if bhyps else (g_cer, g_wer)
        return g_cer, g_wer, b_cer, b_wer

    base_dev_cache = None

    def _get_base_dev_cache():
        nonlocal base_dev_cache
        if base_dev_cache is not None:
            return base_dev_cache
        cached = []
        for i, (_, txt, draw) in enumerate(base_dev_rows):
            if use_stereo:
                sim_mod = REPLAY_STEREO if in_features >= F_STEREO_V5 else sim_stereo
                feats = sim_mod.eval_sample(draw, 9000 + i, wild=False)
            elif is_v4:
                feats = REPLAY_MONO.eval_sample(draw, 9000 + i, hand="planted")
            elif in_features >= 11:
                feats, _ = sample_to_v3_features(draw, np.random.default_rng(9000 + i), mode="val_clean", step_ratio=0.19, max_steps=288)
            else:
                feats, _ = sample_to_v2_features(draw, np.random.default_rng(9000 + i), mode="val_clean", step_ratio=0.19, max_steps=288)
            if feats is not None:
                cached.append((txt, np.asarray(feats, dtype=np.float32)))
        base_dev_cache = cached
        return base_dev_cache

    @torch.no_grad()
    def eval_base_dev(eval_net):
        if not base_dev_rows:
            return None
        cached = _get_base_dev_cache()
        if not cached:
            return None
        eval_net.eval()
        refs, hyps = [], []
        for txt, feats in cached:
            if is_v4:
                x = torch.from_numpy(feats).unsqueeze(0).to(device)
                lp = eval_net(x, torch.tensor([len(feats)], device=device))[0]
            else:
                x = torch.zeros(1, 288, feats.shape[1], dtype=torch.float32)
                x[0, : len(feats)] = torch.from_numpy(feats)
                lp, _ = eval_net(x.to(device))
            lp_np = lp[0, : (len(feats) + 1) // 2].cpu().numpy()
            refs.append(txt)
            hyps.append(greedy_ctc_decode(lp_np))
        cer, _ = compute_cer_wer(refs, hyps)
        return cer

    # Early exit for --score-only BEFORE training-size checks and BEFORE loading replay_gen / base_params / ema_model
    if args.score_only:
        score_set = items + cross_day_items
        rows, sess_list = [], []
        g, gw, b, bw = eval_personal(model, score_set, rows, sess_list)
        if not rows:
            print(f"{base_path}: 0 valid personal lines to score.")
            return
        e, L = np.array([x for _, x in rows], float), np.array([len(t) for t, _ in rows], float)
        n_sess = len(set(sess_list))
        rng = np.random.default_rng(0)
        if n_sess >= 3:
            by_s = {}
            for idx, s in enumerate(sess_list):
                by_s.setdefault(s, []).append(idx)
            g_e = np.array([e[g_idx].sum() for g_idx in by_s.values()], float)
            g_l = np.array([L[g_idx].sum() for g_idx in by_s.values()], float)
            pick = rng.integers(len(g_e), size=(4000, len(g_e)))
            lo, hi = np.percentile(100 * g_e[pick].sum(1) / np.maximum(1, g_l[pick].sum(1)), [2.5, 97.5])
            ci_tag = f"{n_sess} sessions"
        else:
            pick = rng.integers(len(e), size=(4000, len(e)))
            lo, hi = np.percentile(100 * e[pick].sum(1) / np.maximum(1, L[pick].sum(1)), [2.5, 97.5])
            ci_tag = f"{n_sess} session; cross-session ~1.5-2x wider"
        base = eval_base_dev(model)
        print(f"{base_path}: {len(rows)} personal lines ({ci_tag}), beam CER {b:.1f}% [{lo:.0f}-{hi:.0f}] WER {bw:.1f}%, greedy CER {g:.1f}%" + (f" | general dev lines, greedy {base:.1f}%" if base is not None else ""))
        if cross_day_items:
            xg, _, xb, xbw = eval_personal(model, cross_day_items)
            print(f"  Cross-day holdout ({len(cross_day_items)} lines): beam CER {xb:.1f}% WER {xbw:.1f}%, greedy CER {xg:.1f}%")
        return

    if len(items) < 5:
        if use_stereo:
            print(f"Found only {len(items)} Stereo 3D personal samples in {data_dir}.")
            print("Record 20-50 dual-camera sentences in PenTop (3D Dual-Cam ON -> Personal Fine-Tuning Deck) first!")
        else:
            print(f"Found only {len(items)} personal samples in {data_dir}.")
            print("Record at least 10-50 real sentences in PenTop (Settings -> Decoding -> Personal Fine-Tuning Deck) first!")
        sys.exit(1)

    # Split personal clips: prefer our 10 dedicated sealed eval prompts if present; else 20% unique prompt holdout
    if args.refit_all:
        train_items = list(items)
        val_items = [it for it in items if it[text_idx] in SEALED_PERSONAL_EVAL_PROMPTS]
        if not val_items:
            val_items = items[: max(2, len(items) // 5)]
    else:
        sealed = SEALED_PERSONAL_EVAL_PROMPTS | saved_eval_texts(data_dir)   # one prompt recorded twice stays on one side
        sealed_hits = [it for it in items if it[text_idx] in sealed]
        non_sealed = [it for it in items if it[text_idx] not in sealed]
        if len(sealed_hits) >= 3 and len(non_sealed) >= 5:
            val_items = sealed_hits
            train_items = non_sealed
        else:
            texts = sorted({it[text_idx] for it in items})
            np.random.default_rng(0).shuffle(texts)
            held = set(texts[: max(2, len(texts) // 5)])
            val_items = [it for it in items if it[text_idx] in held]
            train_items = [it for it in items if it[text_idx] not in held]
    if len(train_items) < 3:
        print("Too few different sentences: record more prompts first.")
        sys.exit(1)

    # Full multi-writer replay: stream asynchronously via lightweight non-torch loader_v4.Stream worker
    # (for v4/v5/v6) or bounded pre-sampled pool (for legacy v2/v3) so MPS never stalls on CPU physics!
    replay_gen = None
    if (loader_v4.PACKED / "index.pkl").exists():
        if is_v4 and in_features in (12, 18, 19):
            sim_name = (
                (REPLAY_STEREO.__name__ if in_features >= F_STEREO_V5 else "sim_stereo")
                if use_stereo
                else REPLAY_MONO.__name__
            )
            replay_gen = ReplayStreamPool(sim_name, seed=99, frames=4096, min_batch=4)
        else:
            raw_gen = loader_v4.Generator(loader_v4.PACKED)
            replay_gen = CachedReplayPool(raw_gen, in_features=in_features, max_samples=512, seed=99)
            del raw_gen
    if replay_gen is None:
        print("Warning: ml/data/packed/ not found; run `python3 ml/loader_v4.py --prepare` for full multi-writer replay.")

    # Snapshot frozen base weights theta_0 for L2-SP anchor + EMA shadow model (0.992)
    effective_lr = args.lr if args.lr is not None else (1e-3 if args.adapter != "none" else 3e-4)
    base_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    ema_model = copy.deepcopy(model).to(device)
    ema_model.requires_grad_(False)

    def _make_base_net():
        if is_v4:
            net = PenTopV4(ckpt["config"])
        else:
            net = PenTopCTCNet(in_features=in_features, num_classes=NUM_CLASSES, hidden=hidden, num_blocks=num_blocks)
        net.load_state_dict(ckpt["model_state"])
        return net

    # The installed model's own label: the two-camera checkpoint calls itself just "v4", but the app knows a two-camera model by "stereo"
    raw_ver = (meta_obj.get("version") if meta_obj.get("inFeatures") == in_features else None) or ckpt.get("version")
    if raw_ver and ("stereo" in str(raw_ver)) == bool(use_stereo):
        base_ver = str(raw_ver).removesuffix("-personal")
    elif use_stereo:
        base_ver = "v6-stereo" if in_features >= F_STEREO_V5 else "v4-stereo"
    else:
        base_ver = "v4r" if is_v4 else "v3"
    mode_lbl = f"{base_ver} {in_features}ch"
    print(
        f"Fine-tuning from {base_path.name} ({mode_lbl}) on {device} | personal train={len(train_items)}, personal val={len(val_items)} | epochs={args.epochs} | adapter={args.adapter} | lr={effective_lr:g}",
        flush=True,
    )
    if args.adapter != "none":
        probe = _make_base_net()
        finfo = attach_film_adapters(probe, include_stem=(args.adapter == "film+stem"))
        print(
            f"Adapter [{args.adapter}]: wrapped {finfo['n_norms']} norm layers | trainable={finfo['trainable_params']:,} / {finfo['total_params']:,} "
            f"(film={finfo['film_params']:,}, stem.0={finfo['stem_params']:,}) | film_wd=1e-2 (folds algebraically into base at export)",
            flush=True,
        )
        del probe
    pre_g, _, pre_b, _ = eval_personal(ema_model)
    pre_base = eval_base_dev(ema_model)
    base_str = f" | Base Dev CER={pre_base:.2f}%" if pre_base is not None else ""
    print(f"Before fine-tuning -> Personal Greedy CER={pre_g:.2f}% | Beam CER={pre_b:.2f}%{base_str}", flush=True)

    def fit(fit_items, verbose=True):
        """Tune from the base weights on fit_items; the result is in ema_model (already folded back to base arch when --adapter != none). No held-out line is looked at while training."""
        model.load_state_dict(ckpt["model_state"])
        bank = slice_personal_stereo_words(model, fit_items, device, in_features=in_features, max_steps=max_steps) if use_stereo else []
        if use_stereo and verbose:
            print(f"CTC forced-aligned {len(bank)} personal stereo words for sentence remixing.", flush=True)
        spe = max(400, len(fit_items) * 16)
        if use_stereo:
            ds = StereoPersonalFineTuneDataset(
                fit_items, bank, replay_gen, in_features=in_features, max_steps=max_steps, samples_per_epoch=spe
            )
        else:
            ds = PersonalFineTuneDataset(fit_items, replay_gen, in_features=in_features, samples_per_epoch=spe)
        loader = DataLoader(
            ds,
            batch_size=16 if is_v4 else 24,
            shuffle=True,
            num_workers=0,
            collate_fn=functools.partial(collate, max_steps=max_steps),
            drop_last=True,
        )

        if args.adapter == "none":
            work_model = model
            work_ema = ema_model
            work_ema.load_state_dict(ckpt["model_state"])
            param_groups = build_discriminative_groups(work_model, effective_lr, is_v4)
        else:
            work_model = _make_base_net()
            attach_film_adapters(work_model, include_stem=(args.adapter == "film+stem"))
            work_model = work_model.to(device)
            work_ema = copy.deepcopy(work_model).to(device)
            work_ema.requires_grad_(False)
            param_groups = build_film_param_groups(work_model, effective_lr, film_wd=1e-2)

        e_floats = [v for v in work_ema.state_dict().values() if v.is_floating_point()]
        m_floats = [v for v in work_model.state_dict().values() if v.is_floating_point()]
        trainable_params = [p for p in work_model.parameters() if p.requires_grad]

        opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(loader)))

        step_idx = 0
        for ep in range(1, args.epochs + 1):
            ds.set_epoch(ep)
            work_model.train()
            # Keep BatchNorm1d frozen to base stats (LayerNorm in v5 trains safely!)
            for m in work_model.modules():
                if isinstance(m, torch.nn.BatchNorm1d):
                    m.eval()
            tot_loss = 0.0
            steps = 0
            for batch in loader:
                if batch is None:
                    continue
                feats, pens, feat_lens, targets, target_lens, _ = batch
                out_lens = (feat_lens + 1) // 2
                opt.zero_grad(set_to_none=True)
                if is_v4:
                    lp, pp, inter = work_model(feats.to(device), feat_lens.to(device), return_inter=True)
                else:
                    lp, pp = work_model(feats.to(device))
                    inter = None

                ctc = lambda p: F.ctc_loss(p.transpose(0, 1).to("cpu"), targets, out_lens, target_lens, blank=0, zero_infinity=True).to(device)
                loss = ctc(lp)
                if inter is not None:
                    if isinstance(inter, (list, tuple)):
                        iloss = sum(ctc(p) for p in inter) / len(inter)
                    else:
                        iloss = ctc(inter)
                    loss = 0.75 * loss + 0.25 * iloss

                # Stereo pen-down auxiliary supervision (ignores -1 masked fallback frames)
                pd = pens.to(device)
                mask = (torch.arange(lp.shape[1])[None] < out_lens[:, None]).float().to(device)
                pm = mask * (pd >= 0)
                if float(pm.sum()) > 0:
                    pen_loss = (F.binary_cross_entropy_with_logits(pp, pd.clamp(min=0), reduction="none") * pm).sum() / pm.sum().clamp(min=1)
                    loss = loss + 0.25 * pen_loss

                # L2-SP anchor regularization pulling base weights (full FT or film+stem stem.0) toward theta_0
                # (FiLM gamma/beta shrink toward identity 0 via AdamW weight_decay=1e-2)
                l2_conv = torch.zeros((), device=device)
                l2_tail = torch.zeros((), device=device)
                for name, p in work_model.named_parameters():
                    if not p.requires_grad or name not in base_params:
                        continue
                    diff_sq = (p - base_params[name]).pow(2).sum()
                    if name.startswith(("tail.", "ctc_head.", "pen_head.", "inter_head", "sc_projs.")):
                        l2_tail = l2_tail + diff_sq
                    else:
                        l2_conv = l2_conv + diff_sq
                loss = loss + 1e-3 * l2_conv + 5e-3 * l2_tail

                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                step_idx += 1
                d = min(0.992, (1 + step_idx) / (10 + step_idx))
                with torch.no_grad():
                    torch._foreach_lerp_(e_floats, m_floats, 1.0 - d)
                tot_loss += float(loss.item())
                steps += 1

            if device.type == "mps":
                torch.mps.empty_cache()
            if verbose:
                print(f"Epoch {ep:02d}/{args.epochs} | loss={tot_loss/max(1,steps):.3f}", flush=True)

        if args.adapter != "none":
            fold_film_into_base(work_ema)
            ema_model.load_state_dict(work_ema.state_dict())
            del work_model, work_ema, e_floats, m_floats
            if device.type == "mps":
                torch.mps.empty_cache()

    t0 = time.time()
    try:
        if args.folds > 1:
            texts = sorted({it[text_idx] for it in items})
            np.random.default_rng(1).shuffle(texts)
            before, after, cv_sess = [], [], []
            for k in range(min(args.folds, len(texts))):
                out = set(texts[k :: args.folds])
                held = [it for it in items if it[text_idx] in out]
                model.load_state_dict(ckpt["model_state"])
                eval_personal(model, held, before, cv_sess)
                fit([it for it in items if it[text_idx] not in out], verbose=False)
                eval_personal(ema_model, held, after)
                n = sum(len(t) for t, _ in before)
                print(f"Fold {k + 1}/{args.folds}: so far {len(before)} lines, beam CER {100 * sum(e for _, e in before) / n:.1f}% -> {100 * sum(e for _, e in after) / n:.1f}%", flush=True)
            n, eb, ea = sum(len(t) for t, _ in before), [e for _, e in before], [e for _, e in after]
            cv_better = chance_better(eb, ea, sessions=cv_sess if len(cv_sess) == len(eb) else None)
            L = np.array([len(t) for t, _ in before], float)
            rng_b = np.random.default_rng(0)
            by_s = {}
            if len(cv_sess) == len(eb):
                for idx, s in enumerate(cv_sess):
                    by_s.setdefault(s, []).append(idx)
            if len(by_s) >= 3:
                s_groups = list(by_s.values())
                g_l = np.array([L[g_idx].sum() for g_idx in s_groups], float)
                pick = rng_b.integers(len(s_groups), size=(4000, len(s_groups)))
                def band(err_vals):
                    ev = np.asarray(err_vals, float)
                    g_e = np.array([ev[g_idx].sum() for g_idx in s_groups], float)
                    return np.percentile(100 * g_e[pick].sum(1) / np.maximum(1, g_l[pick].sum(1)), [2.5, 97.5])
            else:
                pick = rng_b.integers(len(eb), size=(4000, len(eb)))
                def band(err_vals):
                    ev = np.asarray(err_vals, float)
                    return np.percentile(100 * ev[pick].sum(1) / np.maximum(1, L[pick].sum(1)), [2.5, 97.5])
            print(f"Cross-validated on {len(before)} lines (every line read by a model that never saw its text): untouched {100 * sum(eb) / n:.1f}% "
                  f"[{band(eb)[0]:.0f}-{band(eb)[1]:.0f}] -> tuned {100 * sum(ea) / n:.1f}% [{band(ea)[0]:.0f}-{band(ea)[1]:.0f}], chance that tuning helps {100 * cv_better:.0f}%", flush=True)
        else:
            cv_better = None
        val_before, val_after, val_sess = [], [], []
        model.load_state_dict(ckpt["model_state"])
        eval_personal(model, None, val_before, val_sess)
        fit(train_items)
        g_cer, g_wer, b_cer, b_wer = eval_personal(ema_model, None, val_after)
    finally:
        if replay_gen is not None and hasattr(replay_gen, "close"):
            replay_gen.close()

    post_base = eval_base_dev(ema_model)
    base_reg = (post_base - pre_base) if (post_base is not None and pre_base is not None) else 0.0
    p_better = cv_better if cv_better is not None else chance_better([e for _, e in val_before], [e for _, e in val_after], sessions=val_sess)

    # Evaluate cross-day holdout BEFORE deciding passed_personal so --holdout-day --refit-all never bypasses the gate!
    xd_better = None
    xd_gate_pre_b = xd_gate_post_b = None
    xd_gate_n = 0
    xd_used_fresh = False
    if cross_day_items:
        model.load_state_dict(ckpt["model_state"])
        xd_all_before, xd_all_after, xd_all_sess = [], [], []
        xd_pre_g, _, xd_pre_b, xd_pre_bw = eval_personal(model, cross_day_items, xd_all_before, xd_all_sess)
        xd_post_g, _, xd_post_b, xd_post_bw = eval_personal(ema_model, cross_day_items, xd_all_after)
        known = {it[text_idx] for it in train_items}
        again = [it for it in cross_day_items if it[text_idx] in known]
        fresh = [it for it in cross_day_items if it[text_idx] not in known]
        xd_f_before, xd_f_after, xd_f_sess = [], [], []
        f0 = f1 = None
        if again:                                 # a sentence that was tuned on is read better on any day, so it says little about new sentences
            print(f"WARNING: {len(again)} of the {len(cross_day_items)} second-day lines repeat sentences that were trained on, so the line below flatters. Film other sentences on the second day.", flush=True)
            if fresh:
                _, _, f0, _ = eval_personal(model, fresh, xd_f_before, xd_f_sess)
                _, _, f1, _ = eval_personal(ema_model, fresh, xd_f_after)
                print(f"  only the {len(fresh)} new sentences: beam {f0:.2f}% -> {f1:.2f}%", flush=True)
        print(f"Cross-day holdout ({len(cross_day_items)} lines, NEVER trained on): greedy {xd_pre_g:.2f}% -> {xd_post_g:.2f}%, beam {xd_pre_b:.2f}% -> {xd_post_b:.2f}% (WER {xd_pre_bw:.1f}% -> {xd_post_bw:.1f}%)", flush=True)

        # Prefer unseen fresh prompts within cross_day_items when >= 3 fresh lines exist (else all cross_day_items)
        if again and len(fresh) >= 3 and len(xd_f_before) >= 3:
            xd_eb = [e for _, e in xd_f_before]
            xd_ea = [e for _, e in xd_f_after]
            xd_sess = xd_f_sess
            xd_gate_pre_b, xd_gate_post_b = f0, f1
            xd_used_fresh = True
        else:
            xd_eb = [e for _, e in xd_all_before]
            xd_ea = [e for _, e in xd_all_after]
            xd_sess = xd_all_sess
            xd_gate_pre_b, xd_gate_post_b = xd_pre_b, xd_post_b
        xd_gate_n = len(xd_eb)
        if xd_gate_n > 0:
            xd_better = chance_better(xd_eb, xd_ea, sessions=xd_sess)

    passed_personal, xd_degraded, gate_reason = evaluate_personal_gate(
        refit_all=bool(args.refit_all),
        cv_better=cv_better,
        p_better=p_better,
        has_cross_day=bool(cross_day_items),
        xd_gate_n=xd_gate_n,
        xd_better=xd_better,
        xd_pre_b=xd_gate_pre_b,
        xd_post_b=xd_gate_post_b,
    )
    if xd_degraded:
        print(
            f"WARNING: Cross-day holdout degraded by {xd_gate_post_b - xd_gate_pre_b:+.2f} pt "
            f"({xd_gate_pre_b:.2f}% -> {xd_gate_post_b:.2f}%, chance better {100 * xd_better:.0f}% across {xd_gate_n} lines); "
            f"failing personal acceptance gate cleanly!",
            flush=True,
        )
    passed_base = post_base is not None and base_reg <= 1.5

    ckpt_prefix = (f"pentop_{base_ver.replace('-', '_')}_personal") if use_stereo else "pentop_ctc_personal"
    accepted = args.force or (passed_personal and passed_base)
    out_ckpt = CKPT_DIR / f"{ckpt_prefix}_{'best' if accepted else 'rejected'}.pt"

    dev_meta = ckpt.get("dev") if ckpt.get("dev") is not None else meta_obj.get("dev")
    save_obj = {
        "model_state": {k: v.cpu().clone() for k, v in ema_model.state_dict().items()},
        "in_features": in_features,
        "hidden": hidden,
        "num_blocks": num_blocks,
        "epoch": args.epochs,
        "val_clean_cer": g_cer,
        "val_beam_cer": b_cer,
        "val_noisy_cer": ckpt.get("val_noisy_cer", 0),
        "pen_f1": ckpt.get("pen_f1", 0),
        "version": f"{base_ver}-personal",
        "adapter": args.adapter,
    }
    if dev_meta is not None:
        save_obj["dev"] = dev_meta
    if is_v4:
        save_obj["config"] = ckpt["config"]
    torch.save(save_obj, out_ckpt)

    base_msg = f" | Base Dev CER {pre_base:.2f}% -> {post_base:.2f}% (delta {base_reg:+.2f}%)" if post_base is not None else ""
    print(f"\nPersonal fine-tuning complete in {(time.time()-t0)/60:.1f} min! Saved {out_ckpt.name}")
    print(f"Personal CER: greedy {pre_g:.2f}% -> {g_cer:.2f}%, beam {pre_b:.2f}% -> {b_cer:.2f}%{base_msg}")

    if args.refit_all and cv_better is None:      # the sealed lines were trained on in this run
        if cross_day_items and xd_gate_n > 0:
            xd_tag = f"{xd_gate_n} unseen cross-day lines" if xd_used_fresh else f"{xd_gate_n} cross-day lines"
            if xd_gate_n >= 3:
                print(f"Cross-day personal gate (--refit-all, {xd_tag}): beam {xd_gate_pre_b:.2f}% -> {xd_gate_post_b:.2f}%, chance that tuning helps {100 * xd_better:.0f}% (need >= 90%) -> {'PASS' if passed_personal else 'FAIL'}")
            else:
                print(f"Cross-day personal gate (--refit-all, {xd_tag}, <3 lines): beam {xd_gate_pre_b:.2f}% -> {xd_gate_post_b:.2f}% (need <= +0.50 pt) -> {'PASS' if passed_personal else 'FAIL'}")
        else:
            print("The personal score above is NOT a test: --refit-all trained on those lines too, and the install check on them is off. Judge by the second-day line, by --folds, or by the run without --refit-all.")
    else:
        print(f"Chance that tuning helps on unseen prompts (paired, {'cross-validation' if cv_better is not None else str(len(val_after)) + ' held-out lines'}): {100 * p_better:.0f}%")
        if cross_day_items and xd_gate_n > 0 and xd_better is not None:
            xd_tag = f"{xd_gate_n} unseen cross-day lines" if xd_used_fresh else f"{xd_gate_n} cross-day lines"
            print(f"Cross-day check ({xd_tag}): beam {xd_gate_pre_b:.2f}% -> {xd_gate_post_b:.2f}%, chance better {100 * xd_better:.0f}%" + (" -> VETOED" if xd_degraded else ""))
    if args.dry_run:
        print("Dry run: browser model left unchanged.")
        return
    if not accepted:
        print("Gate NOT passed (needs a 90% chance of a real personal gain, and at most +1.5 points on general lines). Browser model left unchanged. Use --force to override.")
        return

    live_name = "pentop-v4-stereo.onnx" if use_stereo else "pentop-ctc.onnx"
    live = ROOT.parent / "models" / live_name
    backup = live.with_name(f"{live.stem}.base.onnx")
    if live.exists() and not backup.exists():
        shutil.copy2(live, backup)
        if meta_p.exists():
            shutil.copy2(meta_p, meta_p.with_name(f"{live.stem}.base-meta.json"))
        print(f"Kept previous base model as {backup.name}")
    print(f"Exporting updated models/{live_name} ...")
    if use_stereo:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "export_v4.py"),
                "--ckpt", str(out_ckpt),
                "--out", str(live),
                "--steps", str(max_steps),
                "--step-ratio", str(STEP_RATIO_STEREO),
                "--version", f"{base_ver}-personal",
            ],
            check=True,
        )
    elif is_v4:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "export_v4.py"),
                "--ckpt", str(out_ckpt),
                "--out", str(live),
                "--steps", str(max_steps),
                "--version", f"{base_ver}-personal",
            ],
            check=True,
        )
    else:
        subprocess.run([sys.executable, str(ROOT / "export_onnx.py"), "--ckpt", str(out_ckpt)], check=True)
    if meta_p.exists():                           # ml/score_samples.mjs keeps these lines out of the before/after comparison
        m = _safe_load_json(meta_p)
        if m is not None:
            m["tunedOn"] = sorted({Path(it[fname_idx]).name for it in train_items})
            meta_p.write_text(json.dumps(m, indent=2))
    print(f"PRIVATE: models/{live_name} now holds your handwriting style and git tracks that file. Do not commit or push it. To undo: copy models/{backup.name} back over it (and {live.stem}.base-meta.json over {meta_p.name}).")
    print("Done! Hard-refresh http://localhost:4173 to use your personalized PenTop neural model.")


if __name__ == "__main__":
    main()
