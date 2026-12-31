#!/usr/bin/env python3
"""
PenTop Independent Letter Test (Item 5)

Cuts recorded Letter Sheet rows (`set: "letters"`, 25 rows of a-z x10 and 0-9 x5) into letters
and matches them purely by geometric shape (nearest neighbour, DTW + Euclidean). The match uses no neural model.

Where to cut (two cameras): the two-camera reader knows the text of the row and says roughly WHERE each letter is; the cut
is then put on the rightward jump between two letters. Cutting at pen lifts alone (`--cut lifts`) fails with ordinary height
noise: on simulated sheets whose sentences were read well it gave 8-12% and blamed the tracking.

What the a-z number means with all 25 rows (simulated two-camera sheets, 8 writers; chance is 3.8%):
  - 40% or more: the tracking keeps the letter shapes. If sentences are still read badly, the reader is at fault: tune it.
  - 30-40%: usual with some tracker noise. Look at the sentence scores as well.
  - under 30%: barrel wobble, sliding along the pen or a moved camera spoils the shapes: fix the tracking first.
Fewer rows give lower numbers, so the limits move down (22 and 32 with the first 9 rows). Nine rows, about 4 minutes of
writing, put good and bad tracking in the right order 91% of the time, all 25 rows 97%: film the first 9 before the sentences.

Usage:
  python3 ml/letter_test.py                        # score all letter rows in ml/data/personal/
  python3 ml/letter_test.py --mode both            # compare 3D stereo vs 1-cam Cam 1 side by side
  python3 ml/letter_test.py --train-day 2026-12-26 --test-day 2026-12-27   # cross-day test!
  python3 ml/letter_test.py path/to/dir_or_files... [--include-slipped] [--json out.json]
"""
import argparse
import collections
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "data" / "personal"
RESAMPLE_N = 32
DTW_BAND = 5


def norm_char(tok: str) -> str:
    t = re.sub(r"[^a-z0-9]", "", tok.lower())
    return t if len(t) == 1 else ""


def is_letter_sheet_obj(obj: dict) -> bool:
    if str(obj.get("set") or "") == "letters":
        return True
    toks = re.sub(r"[^a-z0-9 ]+", " ", str(obj.get("text", "")).lower()).split()
    return len(toks) >= 5 and sum(len(w) == 1 for w in toks) >= 0.8 * len(toks)


def is_slipped_obj(obj: dict) -> bool:
    return any(bool(k.get("offTrack")) for k in (obj.get("captureMeta") or {}).get("takes") or [])


def sample_day(obj: dict, fname: str) -> str:
    saved = str(obj.get("savedAt") or "")
    try:                                          # savedAt is UTC: an evening in New York is already the next day there, so use this Mac's own calendar day
        return datetime.fromisoformat(saved.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d")
    except ValueError:
        pass
    m = re.search(r"(\d{4}-\d{2}-\d{2})", fname)
    return m.group(1) if m else "unknown"


def sample_session(obj: dict, fname: str) -> str:
    if obj.get("session") or obj.get("sessionId"):
        return str(obj.get("session") or obj.get("sessionId"))
    cal_id = ((obj.get("captureMeta") or {}).get("calibration") or {}).get("id")
    if cal_id:
        return str(cal_id)
    return sample_day(obj, fname)


def _stitch_stereo_letter_lines(rec_lines: list, z_thresh: float = 1.0) -> list:
    """Baseline-center and stitch multi-row stereo letter-sheet takes horizontally so wrapped
    rows never inject a backward X carriage-return jump into H normalization or Kadane DP cuts."""
    valid_rows = [
        [p for p in ln if isinstance(p, dict) and not p.get("gap") and np.isfinite(p.get("xMm", np.nan)) and np.isfinite(p.get("yMm", np.nan))]
        for ln in (rec_lines or [])
    ]
    valid_rows = [r for r in valid_rows if len(r) >= 4]
    if not valid_rows:
        return []
    if len(valid_rows) == 1:
        return valid_rows[0]

    stitched = []
    cur_x_edge = None
    cur_h = 4.0
    cur_t_end = None
    for row in valid_rows:
        xs = np.asarray([float(p["xMm"]) for p in row], dtype=np.float64)
        ys = np.asarray([float(p["yMm"]) for p in row], dtype=np.float64)
        down_ys = [float(p["yMm"]) for p in row if p.get("zValid", True) and float(p.get("zMm", 0.0)) < z_thresh]
        y_ref = np.asarray(down_ys if len(down_ys) >= 4 else ys, dtype=np.float64)
        y_med = float(np.median(y_ref))
        h_est = max(4.0, float(np.percentile(y_ref, 90) - np.percentile(y_ref, 10)))
        x_lo, x_hi = float(xs.min()), float(xs.max())
        t_first = float(row[0].get("t", 0.0))

        if cur_x_edge is None:
            x_shift = 0.0
            t_shift = 0.0
        else:
            gap_x = 1.2 * max(cur_h, h_est)
            x_shift = (cur_x_edge + gap_x) - x_lo
            t_shift = (cur_t_end + 80.0) - t_first
            prev_p = stitched[-1]
            bridge = dict(prev_p)
            bridge["xMm"] = float(prev_p["xMm"]) + 0.5 * gap_x
            bridge["yMm"] = 0.0
            bridge["zMm"] = max(3.5, z_thresh + 2.5)
            bridge["zValid"] = True
            bridge["penDown"] = False
            bridge["gap"] = False
            bridge["t"] = cur_t_end + 40.0
            stitched.append(bridge)

        for p in row:
            cp = dict(p)
            cp["xMm"] = float(p["xMm"]) + x_shift
            cp["yMm"] = float(p["yMm"]) - y_med
            cp["t"] = float(p.get("t", t_first)) + t_shift
            cp["gap"] = False
            stitched.append(cp)

        cur_x_edge = x_hi + x_shift
        cur_h = h_est
        cur_t_end = float(stitched[-1]["t"])
    return stitched


def extract_row_series(obj: dict, mode: str):
    """Return (x, y, z, down, t_sec, z_thresh, is_metric) or None."""
    if mode == "stereo":
        if obj.get("source") != "stereo-3d":
            return None
        z_thresh = max(0.95, float((obj.get("stereoCalib") or {}).get("zThreshMm", 1.0)))
        pts = _stitch_stereo_letter_lines(obj.get("lines") or [], z_thresh=z_thresh)
        if len(pts) < 20:
            return None
        x = np.asarray([float(p["xMm"]) for p in pts], dtype=np.float64)
        y = np.asarray([float(p["yMm"]) for p in pts], dtype=np.float64)
        z = np.asarray([float(p.get("zMm", 0.0)) for p in pts], dtype=np.float64)
        t = np.asarray([float(p.get("t", 0.0)) for p in pts], dtype=np.float64)
        t = (t - t[0]) / 1000.0
        down = z < z_thresh
        return x, y, z, down, t, z_thresh, True

    # Monocular Cam 1 track (works on BOTH stereo-3d samples via stereoRawLines[].cam1 and mono samples!)
    if obj.get("source") == "stereo-3d" and obj.get("stereoRawLines"):
        w = float(((obj.get("captureMeta") or {}).get("cam1") or {}).get("width") or 1280)
        h = float(((obj.get("captureMeta") or {}).get("cam1") or {}).get("height") or 720)
        aspect = h / max(1.0, w)
        pts = [p for seg in obj["stereoRawLines"] for p in (seg.get("cam1") or []) if p.get("v")]
        if len(pts) < 20:
            return None
        tx = np.asarray([float(p["x"]) / w for p in pts], dtype=np.float64)
        ty = np.asarray([float(p["y"]) / w for p in pts], dtype=np.float64)
        t = np.asarray([float(p["t"]) for p in pts], dtype=np.float64)
        t = (t - t[0]) / 1000.0
        mirror_x = obj.get("mirrorX", True) is not False
        ey = (obj.get("stereoCalib") or {}).get("ey")
        flat = bool(obj.get("invertY", False))
        y_gain = float(obj.get("yGain", 1.41))
        if ey and len(ey) == 3 and abs(ey[1]) > 0.1 and (ey[1] < 0) != flat:
            flat = ey[1] < 0
            y_gain = 2.37 if flat else 1.41
        x = (1.0 - tx) if mirror_x else tx
        y = (aspect - ty) if flat else ty
        y = aspect * 0.5 + (y - aspect * 0.5) * y_gain
        z = np.zeros_like(x)
        down = np.ones(len(x), dtype=bool)
        return x * 320.0, y * 320.0, z, down, t, 1.0, False

    raw_pts = [p for ln in (obj.get("rawLines") or []) for p in ln if not p.get("gap") and np.isfinite(p.get("tx", np.nan))]
    if len(raw_pts) < 20:
        return None
    tx = np.asarray([float(p["tx"]) for p in raw_pts], dtype=np.float64)
    ty = np.asarray([float(p["ty"]) for p in raw_pts], dtype=np.float64)
    t = np.asarray([float(p.get("t", 0.0)) for p in raw_pts], dtype=np.float64)
    t = (t - t[0]) / 1000.0
    mirror_x = obj.get("mirrorX", True) is not False
    flat = bool(obj.get("invertY", False))
    y_gain = float(obj.get("yGain", 1.41))
    w = float(((obj.get("captureMeta") or {}).get("cam1") or {}).get("width") or 1280)
    h = float(((obj.get("captureMeta") or {}).get("cam1") or {}).get("height") or 720)
    aspect = h / max(1.0, w)
    x = (1.0 - tx) if mirror_x else tx
    y = (aspect - ty) if flat else ty
    y = aspect * 0.5 + (y - aspect * 0.5) * y_gain
    return x * 320.0, y * 320.0, np.zeros_like(x), np.ones(len(x), dtype=bool), t, 1.0, False


def _clean_down_runs(down: np.ndarray, min_run: int = 3, bridge_gap: int = 2):
    """Smooth 1-2 frame lift/touch noise blips and return [(start, end)] pen-down spans."""
    d = down.copy()
    n = len(d)
    # Bridge tiny 1-2 frame air blips inside a stroke
    i = 0
    while i < n:
        if not d[i]:
            j = i
            while j < n and not d[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= bridge_gap:
                d[i:j] = True
            i = j
        else:
            i += 1
    # Extract contiguous down runs of length >= min_run
    runs = []
    i = 0
    while i < n:
        if d[i]:
            j = i
            while j < n and d[j]:
                j += 1
            if j - i >= min_run:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def segment_row_into_k(x, y, z, down, t, k: int, is_metric: bool):
    """
    Segment one left-to-right letter-sheet row into exact `k` character spans [(start, end), ...].
    - In 3D mode: finds pen-down strokes, scores every inter-stroke boundary by rightward bbox
      advance + center advance + air dwell + lift height (so multi-stroke letters like `t`, `i`,
      `f`, `x` merge cleanly while gaps between letters split cleanly!).
    - If fewer than `k` pen-down runs exist (shallow lifts or 1-cam mode): falls back to finding
      the `k - 1` strongest rightward-transit / high-z / low-dwell cut points spaced across the row.
    """
    n = len(x)
    if k <= 1:
        return [(0, n)], {"method": "single", "n_runs": 1, "med_lift_mm": float("nan")}

    runs = _clean_down_runs(down, min_run=3, bridge_gap=2) if is_metric else []

    if len(runs) >= k:
        # Score every gap between consecutive strokes (runs[i] -> runs[i+1])
        row_span_x = max(1e-3, float(np.percentile(x, 98) - np.percentile(x, 2)))
        char_w = row_span_x / k
        scores = []
        lift_peaks = []
        for i in range(len(runs) - 1):
            a0, a1 = runs[i]
            b0, b1 = runs[i + 1]
            xmax_a = float(np.max(x[a0:a1]))
            xmin_b = float(np.min(x[b0:b1]))
            xmid_a = float(np.median(x[a0:a1]))
            xmid_b = float(np.median(x[b0:b1]))
            # Clear rightward bbox gap is the #1 separator between distinct printed letters vs `t`/`i`/`x` strokes!
            gap_x = (xmin_b - xmax_a) / char_w
            adv_x = (xmid_b - xmid_a) / char_w
            dt_air = max(0.0, float(t[b0] - t[a1 - 1]))
            peak_z = float(np.max(z[a1:b0])) if b0 > a1 else 0.0
            lift_peaks.append(peak_z)
            # Negative/overlapping advance strongly penalizes cutting inside a multi-stroke letter
            score = 2.2 * gap_x + 1.5 * adv_x + 0.6 * min(1.5, dt_air) + 0.15 * min(8.0, peak_z)
            scores.append((score, i))
        # Pick the top (k - 1) boundaries in chronological order
        cut_after = sorted(idx for _, idx in sorted(scores, key=lambda p: -p[0])[: k - 1])
        groups = []
        g_start = 0
        for c in cut_after:
            groups.append((runs[g_start][0], runs[c][1]))
            g_start = c + 1
        groups.append((runs[g_start][0], runs[-1][1]))
        cut_lifts = [lift_peaks[c] for c in cut_after] if cut_after else []
        return groups, {
            "method": "3d-lift-dp",
            "n_runs": len(runs),
            "med_lift_mm": float(np.median(cut_lifts)) if cut_lifts else float("nan"),
        }

    # Fallback when fewer than k pen-down runs exist (1-cam mode or very light lifts):
    # Find k - 1 cut indices via dynamic programming maximizing true inter-letter x-band separation
    # (pen stays strictly right of prior letter's x-band after the cut, avoiding cuts inside z/t/7 bars)
    # plus rightward transit speed, then trim the air-transit bridge around each cut.
    dt = np.maximum(1e-3, np.diff(t))
    vx = np.diff(x) / dt
    vy = np.diff(y) / dt
    speed = np.hypot(vx, vy)
    med_v = max(1e-3, float(np.median(speed)))
    horiz_right = np.maximum(0.0, vx) / (speed + 1e-6)
    row_span_x = max(1e-3, float(np.percentile(x, 98) - np.percentile(x, 2)))
    char_w = row_span_x / k

    win = max(6, int(0.65 * n / k))
    guard = max(1, min(3, n // (k * 8)))
    cut_score = np.full(n, -1e6, dtype=np.float64)
    for i in range(2, n - 2):
        l0, l1 = max(0, i - win), max(1, i - guard)
        r0, r1 = min(n - 1, i + guard), min(n, i + win)
        sep_x = (float(np.min(x[r0:r1])) - float(np.max(x[l0:l1]))) / char_w
        adv_x = (float(np.median(x[r0:r1])) - float(np.median(x[l0:l1]))) / char_w
        transit = float(horiz_right[i - 1] * min(3.0, speed[i - 1] / med_v))
        z_bonus = (0.6 * float(z[i])) if is_metric else 0.0
        cut_score[i] = 3.0 * sep_x + 1.2 * adv_x + 0.6 * transit + z_bonus

    min_len = max(4, n // (k * 4))
    max_len = max(min_len + 4, int((n / k) * 2.4))
    # DP[c, i] = best score placing c-th boundary at sample index i (c = 1..k-1)
    dp = np.full((k, n), -1e18, dtype=np.float64)
    prev = np.full((k, n), -1, dtype=np.int32)
    for i in range(min_len, min(n - (k - 1) * min_len, max_len) + 1):
        dp[1, i] = cut_score[i]
    for c in range(2, k):
        lo_i = c * min_len
        hi_i = n - (k - c) * min_len
        for i in range(lo_i, hi_i + 1):
            j0 = max((c - 1) * min_len, i - max_len)
            j1 = i - min_len
            if j1 < j0:
                continue
            window = dp[c - 1, j0 : j1 + 1]
            best_rel = int(np.argmax(window))
            if window[best_rel] > -1e17:
                dp[c, i] = window[best_rel] + cut_score[i]
                prev[c, i] = j0 + best_rel

    end_lo = max((k - 1) * min_len, n - max_len)
    end_hi = n - min_len
    if end_hi >= end_lo and np.max(dp[k - 1, end_lo : end_hi + 1]) > -1e17:
        cur = end_lo + int(np.argmax(dp[k - 1, end_lo : end_hi + 1]))
        cuts = [cur]
        for c in range(k - 1, 1, -1):
            cur = int(prev[c, cur])
            cuts.append(cur)
        cuts.reverse()
    else:
        cuts = [int(round((i + 1) * n / k)) for i in range(k - 1)]

    # Trim the pure rightward air-transit bridge around each cut so letters don't carry tail hooks
    bounds = [0] + cuts + [n]
    groups = []
    for idx in range(k):
        s0, s1 = bounds[idx], bounds[idx + 1]
        if idx > 0:
            c = bounds[idx]
            peak_vx = max(0.0, float(vx[max(0, c - 1)]))
            limit = min(s1 - 4, c + max(2, int(0.35 * (s1 - s0))))
            while s0 < limit and s0 < len(vx) and vx[s0] > 0.45 * peak_vx and horiz_right[s0] > 0.65:
                s0 += 1
        if idx < k - 1:
            c = bounds[idx + 1]
            peak_vx = max(0.0, float(vx[min(len(vx) - 1, max(0, c - 1))]))
            limit = max(s0 + 4, c - max(2, int(0.35 * (s1 - s0))))
            while s1 > limit and (s1 - 2) >= 0 and vx[s1 - 2] > 0.45 * peak_vx and horiz_right[s1 - 2] > 0.65:
                s1 -= 1
        groups.append((s0, max(s0 + 3, s1)))
    return groups, {"method": "dp-transit-fallback", "n_runs": len(runs), "med_lift_mm": float("nan")}


def normalize_letter_shape(x, y, down, n_pts: int = RESAMPLE_N):
    """
    Convert one segmented letter (x, y, down) into a normalized (n_pts, 4) shape template:
      [x_norm, y_norm, 0.5 * cos_theta, 0.5 * sin_theta]
    preserving aspect ratio so narrow letters (`i`, `l`, `1`) remain distinct from round ones (`o`, `0`).
    """
    use = down if int(down.sum()) >= 4 else np.ones(len(x), dtype=bool)
    xs = x[use].astype(np.float64)
    ys = y[use].astype(np.float64)
    if len(xs) < 3:
        return None

    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    xs = xs - cx
    ys = ys - cy
    w_span = float(np.max(xs) - np.min(xs))
    h_span = float(np.max(ys) - np.min(ys))
    scale = max(1e-3, math.hypot(float(np.std(xs)), float(np.std(ys))), 0.35 * math.hypot(w_span, h_span))
    xs /= scale
    ys /= scale

    ds = np.hypot(np.diff(xs), np.diff(ys))
    cum = np.concatenate([[0.0], np.cumsum(ds)])
    tot = float(cum[-1])
    if tot < 1e-4:
        return None
    grid = np.linspace(0.0, tot, n_pts)
    rx = np.interp(grid, cum, xs)
    ry = np.interp(grid, cum, ys)
    dx = np.gradient(rx)
    dy = np.gradient(ry)
    dn = np.maximum(1e-6, np.hypot(dx, dy))
    return np.stack([rx, ry, 0.5 * dx / dn, 0.5 * dy / dn], axis=1).astype(np.float32), (w_span, h_span)


_READER = None


def _reader():
    """The installed two-camera model, only used to find where each letter of a row is. None if it cannot be loaded."""
    global _READER
    if _READER is None:
        try:
            import onnxruntime as ort
            from features_stereo import extract_stereo_18ch
            from model import encode_text
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 3
            net = ort.InferenceSession(str(ROOT.parent / "models" / "pentop-v4-stereo.onnx"), opts, providers=["CPUExecutionProvider"])
            _READER = (net, extract_stereo_18ch, encode_text) if net.get_inputs()[0].shape[2] == 18 else False
        except Exception as err:
            print(f"Note: letters are cut at the pen lifts, because the reader could not be loaded ({err}). Do not trust a low score.")
            _READER = False
    return _READER or None


def _align(lp: np.ndarray, ids: list) -> list:
    """Middle output frame of every character of a known text (CTC Viterbi), or [] if the text does not fit."""
    n_t, n_s = len(lp), 2 * len(ids) + 1
    if not ids or n_t < len(ids) + 1:
        return []
    ext = np.zeros(n_s, dtype=int)
    ext[1::2] = ids
    emit = lp[:, ext]
    skip = np.zeros(n_s, dtype=bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    dp = np.full(n_s, -1e18)
    dp[0], dp[1] = emit[0, 0], emit[0, 1]
    back = np.zeros((n_t, n_s), dtype=np.int8)
    for t in range(1, n_t):
        moves = np.stack([dp, np.r_[-1e18, dp[:-1]], np.where(skip, np.r_[-1e18, -1e18, dp[:-2]], -1e18)])
        back[t] = moves.argmax(0)
        dp = moves[back[t], np.arange(n_s)] + emit[t]
    s = n_s - 1 if dp[-1] >= dp[-2] else n_s - 2
    if dp[s] < -1e12:
        return []
    path = np.zeros(n_t, dtype=int)
    for t in range(n_t - 1, -1, -1):
        path[t] = s
        s -= back[t, s]
    hits = [np.nonzero(path == 2 * i + 1)[0] for i in range(len(ids))]
    return [float(h[0] + h[-1]) / 2 for h in hits] if all(len(h) for h in hits) else []


def _smooth(a: np.ndarray, k: int = 3) -> np.ndarray:
    w = np.hanning(k + 2)[1:-1]
    return np.convolve(np.pad(a, k // 2, mode="edge"), w / w.sum(), mode="valid")[: len(a)]


def segment_row_with_reader(obj: dict, chars: list, x, y, z, t):
    """[(start, end)] of every letter: the reader finds the letters and inter-letter spaces,
    then cuts only the lifted/rightward inter-letter transit anchored near each space midpoint."""
    reader = _reader()
    if reader is None:
        return None
    net, extract, encode = reader
    z_thresh_raw = float((obj.get("stereoCalib") or {}).get("zThreshMm", 1.0))
    z_thresh = max(0.95, z_thresh_raw)
    pts = _stitch_stereo_letter_lines(obj.get("lines") or [], z_thresh=z_thresh)
    if len(pts) != len(x):
        return None
    val = lambda key, d: np.asarray([float(p[key]) if p.get(key) is not None else d for p in pts], dtype=np.float64)
    zv = np.asarray([1.0 if p.get("zValid", True) else 0.0 for p in pts], dtype=np.float64)
    text = " ".join(chars)
    feats, cum, grid = extract(
        np.stack([x, y], axis=1), z, t, d_page=np.stack([val("dxPage", 0.0), val("dyPage", 0.0), val("dzPage", -1.0)], axis=1),
        miss_mm=val("missMm", 0.5), z_valid=zv,
        z_thresh_mm=z_thresh_raw, max_steps=640, return_clock=True)
    if feats is None:
        return None
    lp = net.run(["log_probs"], {"features": feats[None].astype(np.float32)})[0][0, : (len(feats) + 1) // 2]
    mids = _align(lp, encode(text))
    if len(mids) != len(text):
        return None
    n = len(x)
    at = [int(np.clip(np.searchsorted(cum, grid[int(np.clip(2 * m, 0, len(grid) - 1))]), 0, n - 1)) for m in mids]
    k = len(chars)
    centre = at[::2]                                            # even indices: letter centres
    space_mid = at[1::2]                                        # odd indices: aligned inter-letter SPACE midpoints
    if len(centre) != k or len(space_mid) != k - 1:
        return None
    xs, zs = _smooth(x), _smooth(z)
    char_w = max(1e-3, float(np.percentile(xs, 98) - np.percentile(xs, 2)) / k)
    dt = np.maximum(1e-3, np.diff(t))
    dx_norm = np.diff(xs) / char_w
    if len(zv) != n:
        zv = np.ones(n, dtype=np.float64)
    zv_step = zv[1:] > 0.5
    z_next = zs[1:]
    # Strong pen-down penalty whenever z < z_thresh so Kadane cannot chomp pen-down rightward arches
    # (m, n, h) or crossbars (t, e, z, 2, 7), while cleanly stripping lifted inter-letter transits.
    down_depth = np.clip((z_thresh - z_next) / max(0.5, z_thresh), 0.0, 1.5)
    pen_down_pen = np.where(
        zv_step & (z_next < z_thresh),
        8.0 * dt * (0.4 + 0.6 * down_depth) + 0.90 * np.maximum(0.0, dx_norm) * (0.35 + 0.65 * down_depth),
        0.0,
    )
    lift_bonus = np.where(
        zv_step & (z_next >= z_thresh),
        1.2 * dt * np.clip(z_next - z_thresh, 0.0, 2.5),
        0.6 * dt * np.clip(z_next - z_thresh, -1.0, 2.0),
    )
    gain = dx_norm - 2.0 * dt + lift_bonus - pen_down_pen
    n_gain = len(gain)
    if any(c >= n_gain for c in centre[:-1]):
        return None
    cuts = []
    for i in range(k - 1):                                      # lifted/rightward inter-letter transit anchored near space_mid[i]
        a = centre[i]
        b = min(n_gain, max(centre[i] + 3, centre[i + 1]))
        sm = int(np.clip(space_mid[i], a, max(a, b - 1)))
        gap_len = max(4, b - a)
        half_w = max(6, int(0.45 * gap_len))
        wa = max(a, sm - half_w)
        wb = min(b, sm + half_w + 1)
        if wb <= wa:
            wa, wb = a, b
        dist_scale = max(4.0, 0.35 * gap_len)
        best = (-1e9, sm, min(n_gain, sm + 1))
        run, s = 0.0, wa
        for j in range(wa, wb):
            g_j = float(gain[j]) - 0.04 * (abs(j - sm) / dist_scale)
            if run <= 0.0:
                run, s = 0.0, j
            run += g_j
            if run > best[0]:
                best = (run, s, j + 1)
        if best[0] <= 0.0:
            best_j = max(range(wa, wb), key=lambda j: float(dx_norm[j]) - 0.04 * (abs(j - sm) / dist_scale))
            cuts.append((best_j, min(n_gain, best_j + 1)))
        else:
            cuts.append(best[1:])

    med_step = int(np.median(np.diff(centre))) if k >= 3 else max(4, centre[1] - centre[0])
    spans = []
    for i in range(k):
        if i == 0:
            pad0 = max(centre[1] - centre[0], med_step) * 3 // 4
            a = max(0, centre[0] - pad0)
        else:
            a = cuts[i - 1][1]
        if i < k - 1:
            b = cuts[i][0] + 1
        else:
            pad1 = max(centre[-1] - centre[-2], med_step) * 3 // 4
            b = min(n, centre[-1] + pad1 + 1)
        a = min(a, max(0, n - 4))
        b = max(a + 4, min(n, b))

        # Trim pre-row hover (i == 0) and post-row Save-reach trails (i == k - 1) where z >= z_thresh
        # when z_valid is available and leaving >= 4 frames.
        if i == 0 or i == k - 1:
            has_down = int(((zv[a:b] > 0.5) & (zs[a:b] < z_thresh)).sum()) >= 4
            if has_down:
                if i == 0:
                    while a < b - 4 and zv[a] > 0.5 and zs[a] >= z_thresh:
                        a += 1
                if i == k - 1:
                    while b > a + 4 and zv[b - 1] > 0.5 and zs[b - 1] >= z_thresh:
                        b -= 1
        spans.append((a, max(a + 4, min(n, b))))
    return spans, {"method": "reader", "n_runs": k, "med_lift_mm": float("nan")}


def compute_distance_matrix(templates: list, metric: str = "dtw") -> np.ndarray:
    n = len(templates)
    if metric == "euclid":
        flat = np.stack([t.ravel() for t in templates], axis=0)
        sq = np.sum(flat * flat, axis=1, keepdims=True)
        d2 = np.maximum(0.0, sq + sq.T - 2.0 * (flat @ flat.T))
        return np.sqrt(d2) / math.sqrt(len(templates[0]))
    # Sakoe-Chiba banded DTW for all pairs at once with a 2-row rolling buffer (16x lower peak RAM)
    P = np.stack(templates).astype(np.float32)
    L = P.shape[1]
    I, J = np.triu_indices(n, 1)
    D = np.zeros((n, n), dtype=np.float64)
    for s in range(0, len(I), 20000):
        a, b = P[I[s : s + 20000]], P[J[s : s + 20000]]
        dp = np.full((2, L + 1, len(a)), np.inf, dtype=np.float32)
        dp[0, 0] = 0.0
        for i in range(1, L + 1):
            cur = i & 1
            prv = 1 - cur
            dp[cur].fill(np.inf)
            for j in range(max(1, i - DTW_BAND), min(L, i + DTW_BAND) + 1):
                cost = np.sqrt(((a[:, i - 1] - b[:, j - 1]) ** 2).sum(axis=1))
                dp[cur, j] = cost + np.minimum(np.minimum(dp[prv, j], dp[cur, j - 1]), dp[prv, j - 1])
        D[I[s : s + 20000], J[s : s + 20000]] = dp[L & 1, L] / L
    return D + D.T


def eval_subset(items: list, D: np.ndarray, train_mask: np.ndarray, test_mask: np.ndarray):
    """Evaluate 1-NN top-1 & top-3 accuracy + per-class breakdown + confusions on test_mask using train_mask.
    Skips test items whose label has no other copy in the candidate pool (avoids guaranteed 0% on singleton classes).
    """
    test_idx = np.nonzero(test_mask)[0]
    train_idx = np.nonzero(train_mask)[0]
    if len(test_idx) == 0 or len(train_idx) < 2:
        return None
    train_counts = collections.Counter(items[idx]["label"] for idx in train_idx)
    train_set = set(train_idx.tolist())
    correct1 = []
    correct3 = []
    per_cls = collections.defaultdict(lambda: [0, 0])
    confusions = collections.Counter()
    skipped_labels = set()
    skipped_n = 0

    for i in test_idx:
        true_lbl = items[i]["label"]
        avail = train_counts[true_lbl] - (1 if int(i) in train_set else 0)
        if avail < 1:
            skipped_n += 1
            skipped_labels.add(true_lbl)
            continue
        # Exclude self (if leave-one-out)
        cand = train_idx[train_idx != i]
        if len(cand) == 0:
            continue
        dists = D[i, cand]
        order = np.argsort(dists)
        pred1 = items[cand[order[0]]]["label"]
        # Top-3 distinct predicted labels (ordered by closest neighbor of each class)
        top3 = []
        for idx in order:
            lbl = items[cand[idx]]["label"]
            if lbl not in top3:
                top3.append(lbl)
                if len(top3) == 3:
                    break
        ok1 = pred1 == true_lbl
        ok3 = true_lbl in top3
        correct1.append(1.0 if ok1 else 0.0)
        correct3.append(1.0 if ok3 else 0.0)
        per_cls[true_lbl][1] += 1
        if ok1:
            per_cls[true_lbl][0] += 1
        else:
            confusions[(true_lbl, pred1)] += 1

    if not correct1:
        return None
    c1 = np.asarray(correct1, dtype=np.float64)
    c3 = np.asarray(correct3, dtype=np.float64)
    rng = np.random.default_rng(0)
    boots = c1[rng.integers(len(c1), size=(2000, len(c1)))].mean(axis=1) * 100.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    classes = sorted(per_cls.keys())
    return {
        "n_test": int(len(c1)),
        "n_classes": len(classes),
        "chance_pct": 100.0 / max(1, len(classes)),
        "top1_pct": float(c1.mean() * 100.0),
        "top1_ci": [float(lo), float(hi)],
        "top3_pct": float(c3.mean() * 100.0),
        "per_class": {k: {"ok": v[0], "n": v[1], "acc": 100.0 * v[0] / v[1]} for k, v in per_cls.items()},
        "confusions": [{"true": a, "pred": b, "count": cnt} for (a, b), cnt in confusions.most_common(10)],
        "skipped_unmatchable": int(skipped_n),
        "skipped_labels": sorted(skipped_labels),
    }


def run_mode(loaded: list, mode: str, args):
    items = []
    seg_methods = collections.Counter()
    widths, heights, lifts, down_fracs = [], [], [], []
    skipped_slipped = 0
    reader_rows = 0
    fallback_rows = 0

    for f, obj in loaded:
        if not is_letter_sheet_obj(obj):
            continue
        if not args.include_slipped and is_slipped_obj(obj):
            skipped_slipped += 1
            continue
        day = sample_day(obj, f.name)
        if args.day and day != args.day:
            continue

        chars = [norm_char(tok) for tok in str(obj.get("text", "")).split()]
        chars = [c for c in chars if c]
        if len(chars) < 2:
            continue
        series = extract_row_series(obj, mode)
        if series is None:
            continue
        x, y, z, down, t, z_thresh, is_metric = series
        down_fracs.append(float(down.mean()))
        want_reader = is_metric and args.cut == "reader" and len(chars) >= 3
        cut = segment_row_with_reader(obj, chars, x, y, z, t) if want_reader else None
        if want_reader:
            if cut is not None:
                reader_rows += 1
            else:
                fallback_rows += 1
        spans, info = cut or segment_row_into_k(x, y, z, down, t, len(chars), is_metric)
        seg_methods[info["method"]] += 1
        if np.isfinite(info["med_lift_mm"]):
            lifts.append(info["med_lift_mm"])

        sess = sample_session(obj, f.name)
        row_split = str(obj.get("letterSplit") or "train")
        regime = "reader" if cut is not None else "lifts"
        for ch, (s0, s1) in zip(chars, spans):
            # height noise breaks up `down`; between reader cuts every point belongs to the letter
            normed = normalize_letter_shape(x[s0:s1], y[s0:s1], np.ones(s1 - s0, dtype=bool) if cut else down[s0:s1])
            if normed is None:
                continue
            tpl, (w_sp, h_sp) = normed
            widths.append(w_sp)
            heights.append(h_sp)
            items.append({
                "label": ch,
                "is_digit": ch.isdigit(),
                "template": tpl,
                "file": f.name,
                "day": day,
                "session": sess,
                "split": row_split,
                "regime": regime,
            })

    # Never silently mix reader-cut (all-points) and lift-cut (pen-down-only) normalization regimes in one distance matrix
    mixed_fallback_warn = ""
    if mode == "stereo" and args.cut == "reader" and reader_rows > 0 and fallback_rows > 0:
        kept = [it for it in items if it["regime"] == "reader"]
        dropped = len(items) - len(kept)
        items = kept
        mixed_fallback_warn = (
            f"WARNING: {fallback_rows} of {reader_rows + fallback_rows} row(s) fell back from reader-cut to lift-cut "
            f"({dropped} letters excluded to avoid mixing normalization regimes; use --cut lifts to evaluate all rows under lift-cut)."
        )

    if len(items) < 6:
        if mixed_fallback_warn:
            print(mixed_fallback_warn)
        print(f"[{mode}] Only {len(items)} letter instances found (skipped {skipped_slipped} slipped). Record the Letter Sheet first.")
        return None

    templates = [it["template"] for it in items]
    D_dtw = compute_distance_matrix(templates, metric="dtw")
    D_euc = compute_distance_matrix(templates, metric="euclid")

    all_mask = np.ones(len(items), dtype=bool)
    az_mask = np.asarray([not it["is_digit"] for it in items], dtype=bool)
    dg_mask = np.asarray([it["is_digit"] for it in items], dtype=bool)

    res_all_dtw = eval_subset(items, D_dtw, all_mask, all_mask)
    res_all_euc = eval_subset(items, D_euc, all_mask, all_mask)
    res_az = eval_subset(items, D_dtw, az_mask, az_mask) if az_mask.sum() >= 6 else None
    res_dg = eval_subset(items, D_dtw, dg_mask, dg_mask) if dg_mask.sum() >= 4 else None

    # Optional train -> test row split (built-in 20 train / 5 test letter rows)
    tr_row = np.asarray([it["split"] != "test" for it in items], dtype=bool)
    te_row = np.asarray([it["split"] == "test" for it in items], dtype=bool)
    res_split = eval_subset(items, D_dtw, tr_row, te_row) if tr_row.sum() >= 10 and te_row.sum() >= 5 else None

    # Optional cross-day test (Item 4 + Item 5 combined!)
    days = sorted({it["day"] for it in items})
    res_xday = None
    if args.train_day and args.test_day:
        tr_d = np.asarray([it["day"] == args.train_day for it in items], dtype=bool)
        te_d = np.asarray([it["day"] == args.test_day for it in items], dtype=bool)
        res_xday = eval_subset(items, D_dtw, tr_d, te_d)
    elif len(days) >= 2:
        tr_d = np.asarray([it["day"] != days[-1] for it in items], dtype=bool)
        te_d = np.asarray([it["day"] == days[-1] for it in items], dtype=bool)
        res_xday = eval_subset(items, D_dtw, tr_d, te_d)

    unit = "mm" if mode == "stereo" else "px"
    print(f"\n=== Independent Letter Test [{mode.upper()}] ===")
    if mixed_fallback_warn:
        print(mixed_fallback_warn)
    print(
        f"Letters segmented: {len(items)} ({int(az_mask.sum())} a-z, {int(dg_mask.sum())} 0-9) "
        f"across {len({it['file'] for it in items})} rows, {len(days)} day(s) ({', '.join(days)})"
        + (f" | skipped {skipped_slipped} slipped" if skipped_slipped else "")
    )
    print(
        f"Segmentation: {dict(seg_methods)} | median letter {np.median(widths):.1f} x {np.median(heights):.1f} {unit} "
        f"| pen-down {100 * np.mean(down_fracs):.0f}%"
        + (f" | median inter-letter lift {np.median(lifts):.1f} mm" if lifts else "")
    )

    def fmt(name, r):
        if not r:
            return
        print(
            f"  {name:<26} Top-1: {r['top1_pct']:5.1f}% [{r['top1_ci'][0]:4.1f}, {r['top1_ci'][1]:4.1f}]  "
            f"Top-3: {r['top3_pct']:5.1f}%  (chance {r['chance_pct']:.1f}%, n={r['n_test']})"
        )

    fmt("LOO 1-NN DTW (all)", res_all_dtw)
    fmt("LOO 1-NN Euclid (all)", res_all_euc)
    fmt("LOO 1-NN DTW (a-z)", res_az)
    if res_dg:
        fmt("LOO 1-NN DTW (0-9)", res_dg)
    elif dg_mask.sum() > 0:
        print("  0-9 skipped in LOO: only 1 copy per digit in rows 1-9 — need >= 2 digit rows")
    if res_split:
        fmt("Train->Test rows (DTW)", res_split)
    if res_xday:
        fmt(f"Cross-day -> {args.test_day or days[-1]} (DTW)", res_xday)

    ref = res_az or res_all_dtw
    if ref:
        worst = sorted(ref["per_class"].items(), key=lambda kv: (kv[1]["acc"], -kv[1]["n"]))
        print("\nPer-letter accuracy (worst first):")
        print("  " + "  ".join(f"{k}:{v['ok']}/{v['n']}" for k, v in worst))
        if ref["confusions"]:
            print("Top confusions: " + ", ".join(f"{c['true']}->{c['pred']} ({c['count']})" for c in ref["confusions"][:8]))

        acc = ref["top1_pct"]
        each = ref["n_test"] / max(1, ref["n_classes"])         # copies of each letter
        low, high = (30, 40) if each >= 8 else (25, 35) if each >= 5.5 else (22, 32)
        if not seg_methods.get("reader"):
            verdict = (f"NONE ({acc:.0f}%). " + ("One camera sees the pen top, not the tip, so its path is not letter-shaped." if mode == "mono" else "Cut at pen lifts, which fails with ordinary height noise.")
                       + " A low number here says nothing about the tracking.")
        elif each < 3:
            verdict = f"TOO FEW LETTERS ({each:.0f} of each). Film at least the first 9 rows of the letter sheet."
        elif acc >= high:
            verdict = f"TRACKING KEEPS THE LETTER SHAPES ({acc:.0f}%, {high} or more). If sentences are still read badly, tune the reader (ml/finetune_personal.py)."
        elif acc >= low:
            verdict = f"USABLE, WITH SOME TRACKER NOISE ({acc:.0f}%, {low}-{high}). Go by the sentence scores (ml/score_samples.mjs). Tuning is still worth trying."
        elif acc >= low - 5:                                    # clean simulated sheets scored 27-41%, spoiled ones 13-31%: here the two overlap
            verdict = f"UNCLEAR ({acc:.0f}%, just under {low}). Do not stop filming for this alone: go by ml/check_sample.py --all and the sentence scores (ml/score_samples.mjs)."
        else:
            verdict = f"TRACKING SPOILS THE LETTER SHAPES ({acc:.0f}%, under {low - 5}). Look for sliding along the pen, a wobbling angle or a moved camera (ml/check_sample.py --all) before filming more."
        print(f"\nVERDICT [{mode.upper()}]: {verdict}")

    return {
        "mode": mode,
        "count": len(items),
        "days": days,
        "loo_dtw_all": res_all_dtw,
        "loo_euclid_all": res_all_euc,
        "loo_dtw_az": res_az,
        "loo_dtw_digits": res_dg,
        "split_rows": res_split,
        "cross_day": res_xday,
    }


def main():
    ap = argparse.ArgumentParser(description="Independent geometric shape matcher on PenTop Letter Sheet recordings.")
    ap.add_argument("paths", nargs="*", help="Sample JSON files or directory (default: ml/data/personal/)")
    ap.add_argument("--mode", choices=["auto", "stereo", "mono", "both"], default="auto")
    ap.add_argument("--cut", choices=["reader", "lifts"], default="reader", help="two cameras: where to cut the row (default: the reader finds the letters)")
    ap.add_argument("--day", default="", help="Only inspect letter rows recorded on YYYY-MM-DD")
    ap.add_argument("--train-day", default="", help="Cross-day train day YYYY-MM-DD")
    ap.add_argument("--test-day", default="", help="Cross-day test day YYYY-MM-DD")
    ap.add_argument("--include-slipped", action="store_true", help="Include takes flagged offTrack")
    ap.add_argument("--json", default="", help="Write structured results JSON to path")
    args = ap.parse_args()

    files = []
    for p_str in args.paths or [str(DEFAULT_DIR)]:
        p = Path(p_str)
        if p.is_dir():
            files.extend(sorted(p.glob("*.json")))
        elif p.is_file():
            files.append(p)
    if not files:
        sys.exit(f"No JSON sample files found in {args.paths or [str(DEFAULT_DIR)]}.")

    loaded = []
    for f in files:
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                loaded.append((f, obj))
        except Exception:
            continue
    if not loaded:
        sys.exit(f"No valid JSON sample files found in {args.paths or [str(DEFAULT_DIR)]}.")

    if args.mode == "auto":
        has_stereo = any(is_letter_sheet_obj(obj) and obj.get("source") == "stereo-3d" for _, obj in loaded)
        modes = ["stereo", "mono"] if has_stereo else ["mono"]
    elif args.mode == "both":
        modes = ["stereo", "mono"]
    else:
        modes = [args.mode]

    out = {}
    for m in modes:
        r = run_mode(loaded, m, args)
        if r:
            out[m] = r

    if args.json and out:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
