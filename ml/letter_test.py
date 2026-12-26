#!/usr/bin/env python3
"""
PenTop Independent Letter Test (Item 5)

Cuts recorded Letter Sheet rows (`set: "letters"`, 25 rows of a-z x10 and 0-9 x5)
at pen lifts and matches isolated letters purely by geometric shape (1-NN Sakoe-Chiba
DTW + Euclidean + Nearest-Centroid, ZERO neural model!).

Why this test matters:
  - Chance on a-z is 3.8% (1/26); HW-Spy's simple shape matcher reached ~73-77% on print.
  - Well above chance (>= 55%): tracking captures real letter shapes -> focus on reader/training.
  - Near chance (< 25%): tracking/calibration drift destroys shapes -> fix tracking first.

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
    if len(saved) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}", saved):
        return saved[:10]
    m = re.search(r"(\d{4}-\d{2}-\d{2})", fname)
    return m.group(1) if m else "unknown"


def sample_session(obj: dict, fname: str) -> str:
    if obj.get("session") or obj.get("sessionId"):
        return str(obj.get("session") or obj.get("sessionId"))
    cal_id = ((obj.get("captureMeta") or {}).get("calibration") or {}).get("id")
    if cal_id:
        return str(cal_id)
    return sample_day(obj, fname)


def extract_row_series(obj: dict, mode: str):
    """Return (x, y, z, down, t_sec, z_thresh, is_metric) or None."""
    if mode == "stereo":
        if obj.get("source") != "stereo-3d":
            return None
        pts = [p for ln in (obj.get("lines") or []) for p in ln if not p.get("gap") and np.isfinite(p.get("xMm", np.nan))]
        if len(pts) < 20:
            return None
        x = np.asarray([float(p["xMm"]) for p in pts], dtype=np.float64)
        y = np.asarray([float(p["yMm"]) for p in pts], dtype=np.float64)
        z = np.asarray([float(p.get("zMm", 0.0)) for p in pts], dtype=np.float64)
        t = np.asarray([float(p.get("t", 0.0)) for p in pts], dtype=np.float64)
        t = (t - t[0]) / 1000.0
        z_thresh = max(0.95, float((obj.get("stereoCalib") or {}).get("zThreshMm", 1.0)))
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
    aspect = 0.5625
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


def dtw_distance(a: np.ndarray, b: np.ndarray, band: int = DTW_BAND) -> float:
    """Fast Sakoe-Chiba banded DTW between two (N, D) templates."""
    n = len(a)
    # Pairwise Euclidean step cost (N x N)
    diff = a[:, None, :] - b[None, :, :]
    cost = np.sqrt(np.sum(diff * diff, axis=2))
    dp = np.full((n + 1, n + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        j0 = max(1, i - band)
        j1 = min(n, i + band)
        for j in range(j0, j1 + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, n] / n)


def compute_distance_matrix(templates: list, metric: str = "dtw") -> np.ndarray:
    n = len(templates)
    if metric == "euclid":
        flat = np.stack([t.ravel() for t in templates], axis=0)
        sq = np.sum(flat * flat, axis=1, keepdims=True)
        d2 = np.maximum(0.0, sq + sq.T - 2.0 * (flat @ flat.T))
        return np.sqrt(d2) / math.sqrt(len(templates[0]))
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        ti = templates[i]
        for j in range(i + 1, n):
            d = dtw_distance(ti, templates[j])
            D[i, j] = D[j, i] = d
    return D


def eval_subset(items: list, D: np.ndarray, train_mask: np.ndarray, test_mask: np.ndarray):
    """Evaluate 1-NN top-1 & top-3 accuracy + per-class breakdown + confusions on test_mask using train_mask."""
    test_idx = np.nonzero(test_mask)[0]
    train_idx = np.nonzero(train_mask)[0]
    if len(test_idx) == 0 or len(train_idx) < 2:
        return None
    correct1 = []
    correct3 = []
    per_cls = collections.defaultdict(lambda: [0, 0])
    confusions = collections.Counter()

    for i in test_idx:
        true_lbl = items[i]["label"]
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

    c1 = np.asarray(correct1, dtype=np.float64)
    c3 = np.asarray(correct3, dtype=np.float64)
    rng = np.random.default_rng(0)
    boots = c1[rng.integers(len(c1), size=(2000, len(c1)))].mean(axis=1) * 100.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    classes = sorted({items[i]["label"] for i in test_idx})
    return {
        "n_test": int(len(c1)),
        "n_classes": len(classes),
        "chance_pct": 100.0 / max(1, len(classes)),
        "top1_pct": float(c1.mean() * 100.0),
        "top1_ci": [float(lo), float(hi)],
        "top3_pct": float(c3.mean() * 100.0),
        "per_class": {k: {"ok": v[0], "n": v[1], "acc": 100.0 * v[0] / v[1]} for k, v in per_cls.items()},
        "confusions": [{"true": a, "pred": b, "count": cnt} for (a, b), cnt in confusions.most_common(10)],
    }


def run_mode(files: list, mode: str, args):
    items = []
    seg_methods = collections.Counter()
    widths, heights, lifts, down_fracs = [], [], [], []
    skipped_slipped = 0

    for f in files:
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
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
        spans, info = segment_row_into_k(x, y, z, down, t, len(chars), is_metric)
        seg_methods[info["method"]] += 1
        if np.isfinite(info["med_lift_mm"]):
            lifts.append(info["med_lift_mm"])

        sess = sample_session(obj, f.name)
        row_split = str(obj.get("letterSplit") or "train")
        for ch, (s0, s1) in zip(chars, spans):
            normed = normalize_letter_shape(x[s0:s1], y[s0:s1], down[s0:s1])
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
            })

    if len(items) < 6:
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
    fmt("LOO 1-NN DTW (0-9)", res_dg)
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
        if acc >= 55.0:
            verdict = "STRONG SHAPE SIGNAL (>=55% vs ~4% chance) -> Tracking captures distinct letters; focus on reader/training."
        elif acc >= 25.0:
            verdict = "MODERATE SHAPE SIGNAL (25-55%) -> Partial distortion or light lifts; compare worst letters with page photo."
        else:
            verdict = "WEAK / NEAR-CHANCE SIGNAL (<25%) -> Tracking or calibration drift is destroying shapes; fix tracking BEFORE retraining."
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

    if args.mode == "auto":
        has_stereo = any(
            is_letter_sheet_obj(obj) and obj.get("source") == "stereo-3d"
            for f in files
            for obj in [json.loads(f.read_text(encoding="utf-8"))]
        )
        modes = ["stereo", "mono"] if has_stereo else ["mono"]
    elif args.mode == "both":
        modes = ["stereo", "mono"]
    else:
        modes = [args.mode]

    out = {}
    for m in modes:
        r = run_mode(files, m, args)
        if r:
            out[m] = r

    if args.json and out:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
