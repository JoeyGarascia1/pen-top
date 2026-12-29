#!/usr/bin/env python3
"""Per-Session Unsupervised 5-Parameter Test-Time Adaptation (TTA) for PenTop Stereo 3D.

Estimates a single shared 5-parameter session geometry correction across ALL K >= 5 lines
recorded under one calibration / writing session (never per-line, preventing overfitting):

  1. eps_L    in [-0.18, +0.18]  fractional pen-length correction:
                                 N(eps_L) = N_0 + (eps_L * L_mm) * d_page  (zero re-triangulation!)
                                 with paper-plane z re-anchored via session median dz_ref
  2. rot_deg  in [-8.0,  +8.0]   2D page-plane rotation (deg) around each line's centroid
  3. shear    in [-0.18, +0.18]  horizontal slant shear: x' = x + shear * y
  4. aspect_y in [ 0.82,  1.22]  vertical scale: y' = y * aspect_y
  5. z_bias   in [-0.80, +0.80]  paper-plane height offset (mm) added to valid zMm

Objective (purely unsupervised — zero ground-truth labels):
  - Default: mean active-frame blank-marginalized CTC entropy (Shannon or Tsallis) + mild
    active-frame peakiness term + quadratic prior penalty lambda_reg * ||theta_norm||^2
    so clean sessions do not drift.
  - Optional `--use-beam`: negative beam-search score per character via `beam_search.WordLexicon`.

Optimization:
  - Uses `scipy.optimize.minimize(..., method="Powell")` when SciPy is installed, with a
    clean zero-dependency cyclic coordinate pattern search (step halving) fallback.

Usage:
  python3 ml/session_tta.py ml/data/personal --out-params /tmp/session_tta.json
  python3 ml/session_tta.py ml/data/personal --apply-out /tmp/personal_tta --out-params /tmp/tta.json
  python3 ml/session_tta.py ml/data/personal --use-beam --out-params /tmp/tta_beam.json
  python3 ml/session_tta.py --self-test
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort

ML = Path(__file__).resolve().parent
ROOT = ML.parent
if str(ML) not in sys.path:
    sys.path.insert(0, str(ML))

from features_stereo import F_STEREO_V5, MAX_STEPS_STEREO_V5, STEP_RATIO_STEREO, extract_stereo_18ch
from model import greedy_ctc_decode, normalize_target_text

DEFAULT_MODEL = ROOT / "models" / "pentop-v4-stereo.onnx"
DEFAULT_META = ROOT / "models" / "pentop-v4-stereo-meta.json"
DEFAULT_LEXICON = ROOT / "models" / "lexicon-50k.json"

PARAM_NAMES = ("eps_L", "rot_deg", "shear", "aspect_y", "z_bias")
BOUNDS = (
    (-0.18, 0.18),   # eps_L
    (-8.0, 8.0),     # rot_deg
    (-0.18, 0.18),   # shear
    (0.82, 1.22),    # aspect_y
    (-0.80, 0.80),   # z_bias (mm)
)
IDENTITY_THETA = np.array([0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
PRIOR_SCALES = np.array([0.18, 8.0, 0.18, 0.20, 0.80], dtype=np.float64)
INIT_STEPS = np.array([0.05, 2.5, 0.05, 0.06, 0.25], dtype=np.float64)
# Optimize highest-leverage geometry axes first: rot_deg -> eps_L -> aspect_y -> shear -> z_bias
OPT_PERM = (1, 0, 3, 2, 4)


@dataclass
class StereoLine:
    xy: np.ndarray              # (N, 2) float64 mm
    z: np.ndarray               # (N,) float64 mm
    zv: np.ndarray              # (N,) float64 (1.0 valid, 0.0 fallback)
    t_sec: np.ndarray           # (N,) float64 seconds from line start
    d_page: np.ndarray | None   # (N, 3) float64 unit barrel direction (cap -> nib)
    miss_mm: np.ndarray | None  # (N,) float64 ray miss distance mm
    L_mm: float                 # calibrated pen length mm
    z_thresh: float             # pen-down z threshold mm
    source_file: str = ""
    line_idx: int = 0
    ref_text: str = ""          # ONLY used in --self-test reporting; NEVER read by optimizer


def _safe_load_json(path: Path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _is_letter_sheet(obj: dict) -> bool:
    if str(obj.get("set") or "") == "letters":
        return True
    words = normalize_target_text(str(obj.get("text", ""))).split()
    return len(words) >= 5 and sum(len(w) == 1 for w in words) >= 0.8 * len(words)


def _is_slipped(obj: dict) -> bool:
    return any(bool(k.get("offTrack")) for k in (obj.get("captureMeta") or {}).get("takes") or [])


def _sample_day(obj: dict, fname: str) -> str:
    saved = str(obj.get("savedAt") or "")
    try:
        return datetime.fromisoformat(saved.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d")
    except ValueError:
        pass
    m = re.search(r"(\d{4}-\d{2}-\d{2})", str(fname))
    return m.group(1) if m else "unknown"


def _sample_session(obj: dict, fname: str) -> str:
    if obj.get("session") or obj.get("sessionId"):
        return str(obj.get("session") or obj.get("sessionId"))
    cal_id = ((obj.get("captureMeta") or {}).get("calibration") or {}).get("id")
    return str(cal_id) if cal_id else _sample_day(obj, fname)


def _extract_pen_length_mm(obj: dict) -> float:
    for cand in (
        obj.get("penLengthMm"),
        (obj.get("stereoCalib") or {}).get("penLengthMm"),
        ((obj.get("captureMeta") or {}).get("calibration") or {}).get("penLengthMm"),
    ):
        if cand is not None:
            try:
                val = float(cand)
                if math.isfinite(val) and 50.0 <= val <= 300.0:
                    return val
            except (TypeError, ValueError):
                pass
    return 140.0


def _extract_z_thresh_mm(obj: dict) -> float:
    for cand in (
        obj.get("zThreshMm"),
        (obj.get("stereoCalib") or {}).get("zThreshMm"),
    ):
        if cand is not None:
            try:
                val = float(cand)
                if math.isfinite(val) and 0.1 <= val <= 10.0:
                    return val
            except (TypeError, ValueError):
                pass
    return 1.0


def _raw_point_lists(obj: dict) -> list[list[dict]]:
    """Support both `lines` (ml/data/personal/*.json / retrack.mjs) and `stereoSamples`."""
    if isinstance(obj.get("stereoSamples"), list) and obj["stereoSamples"]:
        ss = obj["stereoSamples"]
        if isinstance(ss[0], dict):
            return [ss]
        if isinstance(ss[0], list):
            return [ln for ln in ss if isinstance(ln, list)]
    if isinstance(obj.get("lines"), list) and obj["lines"]:
        return [ln for ln in obj["lines"] if isinstance(ln, list)]
    return []


def _parse_line_points(pts: list[dict], L_mm: float, z_thresh: float, source_file: str, line_idx: int) -> StereoLine | None:
    valid = [
        p for p in pts
        if isinstance(p, dict)
        and not p.get("gap")
        and p.get("xMm") is not None
        and p.get("yMm") is not None
        and math.isfinite(float(p["xMm"]))
        and math.isfinite(float(p["yMm"]))
    ]
    if len(valid) < 12:
        return None
    xy = np.asarray([[float(p["xMm"]), float(p["yMm"])] for p in valid], dtype=np.float64)
    z = np.asarray([float(p.get("zMm", 0.0)) for p in valid], dtype=np.float64)
    zv = np.asarray([1.0 if p.get("zValid", True) else 0.0 for p in valid], dtype=np.float64)
    t_key = "tMs" if ("tMs" in valid[0]) else "t"
    t0 = float(valid[0].get(t_key, 0.0))
    t_sec = np.asarray([(float(p.get(t_key, t0)) - t0) / 1000.0 for p in valid], dtype=np.float64)
    has_dp = any(
        ("dxPage" in p and "dyPage" in p and "dzPage" in p and p["dxPage"] is not None and math.isfinite(float(p["dxPage"])))
        for p in valid
    )
    if has_dp:
        dp = np.asarray(
            [
                [
                    float(p["dxPage"]) if (p.get("dxPage") is not None and math.isfinite(float(p["dxPage"]))) else 0.0,
                    float(p["dyPage"]) if (p.get("dyPage") is not None and math.isfinite(float(p["dyPage"]))) else 0.0,
                    float(p["dzPage"]) if (p.get("dzPage") is not None and math.isfinite(float(p["dzPage"]))) else -1.0,
                ]
                for p in valid
            ],
            dtype=np.float64,
        )
        norms = np.maximum(1e-6, np.linalg.norm(dp, axis=1, keepdims=True))
        dp = dp / norms
    else:
        dp = None
    has_mm = any("missMm" in p and p["missMm"] is not None and math.isfinite(float(p["missMm"])) for p in valid)
    mm = (
        np.asarray(
            [float(p["missMm"]) if (p.get("missMm") is not None and math.isfinite(float(p["missMm"]))) else 0.5 for p in valid],
            dtype=np.float64,
        )
        if has_mm
        else None
    )
    return StereoLine(
        xy=xy, z=z, zv=zv, t_sec=t_sec, d_page=dp, miss_mm=mm,
        L_mm=L_mm, z_thresh=z_thresh, source_file=source_file, line_idx=line_idx,
    )


def load_session_dir(
    session_dir: Path,
    filter_day: str = "",
    filter_session: str = "",
    include_slipped: bool = False,
) -> tuple[list[StereoLine], list[tuple[Path, dict]]]:
    """Load all valid stereo lines and raw JSON records from a session directory."""
    if not session_dir.exists():
        raise FileNotFoundError(f"Session directory not found: {session_dir}")
    lines: list[StereoLine] = []
    loaded_files: list[tuple[Path, dict]] = []
    for f in sorted(session_dir.glob("*.json")):
        obj = _safe_load_json(f)
        if obj is None or _is_letter_sheet(obj):
            continue
        if not include_slipped and _is_slipped(obj):
            continue
        if filter_day and _sample_day(obj, f.name) != filter_day:
            continue
        if filter_session and _sample_session(obj, f.name) != filter_session:
            continue
        raw_lists = _raw_point_lists(obj)
        if not raw_lists:
            continue
        L_mm = _extract_pen_length_mm(obj)
        z_thresh = _extract_z_thresh_mm(obj)
        file_lines = []
        for idx, pts in enumerate(raw_lists):
            ln = _parse_line_points(pts, L_mm, z_thresh, f.name, idx)
            if ln is not None:
                file_lines.append(ln)
        if file_lines:
            lines.extend(file_lines)
            loaded_files.append((f, obj))
    return lines, loaded_files


def compute_session_dz_ref(lines: list[StereoLine]) -> float:
    """Single session-wide median vertical barrel component dz_ref (re-anchors paper plane under eps_L)."""
    dzs = []
    for ln in lines:
        if ln.d_page is not None:
            m = ln.zv > 0.5
            vals = ln.d_page[m, 2] if int(m.sum()) >= 4 else ln.d_page[:, 2]
            if len(vals):
                dzs.append(vals)
    if not dzs:
        return -0.85
    return float(np.median(np.concatenate(dzs)))


def clamp_theta(theta: np.ndarray) -> np.ndarray:
    out = np.asarray(theta, dtype=np.float64).copy()
    for i, (lo, hi) in enumerate(BOUNDS):
        out[i] = float(np.clip(out[i], lo, hi))
    return out


def transform_line(line: StereoLine, theta: np.ndarray, dz_ref: float):
    """Apply the 5-parameter session correction identically to a StereoLine.

    Order:
      1. Pen-length correction N(eps_L) = N_0 + (eps_L * L_mm) * d_page
         (with z re-anchored by session median dz_ref so paper plane stays at z ~ 0)
      2. 2D page-plane rotation (rot_deg) around line centroid (also rotates d_page xy)
      3. Horizontal slant shear x' = xr + shear * yr
      4. Vertical scale y' = yr * aspect_y
      5. Paper-plane Z bias z' = z + z_bias (on valid z frames)
    """
    eps_L, rot_deg, shear, aspect_y, z_bias = (float(v) for v in theta)
    x = line.xy[:, 0].copy()
    y = line.xy[:, 1].copy()
    z = line.z.copy()
    dp = line.d_page.copy() if line.d_page is not None else None

    if dp is not None and abs(eps_L) > 1e-12:
        dL = eps_L * line.L_mm
        x = x + dL * dp[:, 0]
        y = y + dL * dp[:, 1]
        z = np.where(line.zv > 0.5, z + dL * (dp[:, 2] - dz_ref), z)

    cx = float(np.mean(x))
    cy = float(np.mean(y))
    xc = x - cx
    yc = y - cy

    if abs(rot_deg) > 1e-12:
        rad = math.radians(rot_deg)
        c, s = math.cos(rad), math.sin(rad)
        xr = xc * c - yc * s
        yr = xc * s + yc * c
        if dp is not None:
            dx0, dy0 = dp[:, 0].copy(), dp[:, 1].copy()
            dp[:, 0] = dx0 * c - dy0 * s
            dp[:, 1] = dx0 * s + dy0 * c
    else:
        xr, yr = xc, yc

    x_out = xr + shear * yr + cx
    y_out = yr * aspect_y + cy
    z_out = np.where(line.zv > 0.5, z + z_bias, z) if abs(z_bias) > 1e-12 else z
    return np.stack([x_out, y_out], axis=1), z_out, dp


def apply_theta_to_json_obj(obj: dict, theta: np.ndarray, dz_ref: float, meta_record: dict) -> dict:
    """Return a deep-copied JSON record with the 5-parameter session correction applied."""
    out = copy.deepcopy(obj)
    L_mm = _extract_pen_length_mm(out)
    z_thresh = _extract_z_thresh_mm(out)

    def _transform_point_list(pts: list[dict]):
        valid_idx = [
            i for i, p in enumerate(pts)
            if isinstance(p, dict)
            and not p.get("gap")
            and p.get("xMm") is not None
            and p.get("yMm") is not None
            and math.isfinite(float(p["xMm"]))
            and math.isfinite(float(p["yMm"]))
        ]
        if len(valid_idx) < 4:
            return
        ln = _parse_line_points([pts[i] for i in valid_idx], L_mm, z_thresh, "", 0)
        if ln is None:
            return
        xy_new, z_new, dp_new = transform_line(ln, theta, dz_ref)
        for k, idx in enumerate(valid_idx):
            p = pts[idx]
            p["xMm"] = round(float(xy_new[k, 0]), 4)
            p["yMm"] = round(float(xy_new[k, 1]), 4)
            p["zMm"] = round(float(z_new[k]), 4)
            if dp_new is not None and "dxPage" in p:
                p["dxPage"] = round(float(dp_new[k, 0]), 6)
                p["dyPage"] = round(float(dp_new[k, 1]), 6)
                p["dzPage"] = round(float(dp_new[k, 2]), 6)
            if p.get("zValid", True) and "penDown" in p:
                p["penDown"] = bool(z_new[k] < z_thresh)

    if isinstance(out.get("stereoSamples"), list) and out["stereoSamples"]:
        if isinstance(out["stereoSamples"][0], dict):
            _transform_point_list(out["stereoSamples"])
        elif isinstance(out["stereoSamples"][0], list):
            for ln_pts in out["stereoSamples"]:
                if isinstance(ln_pts, list):
                    _transform_point_list(ln_pts)
    if isinstance(out.get("lines"), list):
        for ln_pts in out["lines"]:
            if isinstance(ln_pts, list):
                _transform_point_list(ln_pts)

    out["sessionTta"] = meta_record
    return out


class SessionTTAObjective:
    """Evaluates an unsupervised CTC confidence (or optional beam-score) objective across all lines in a session."""

    def __init__(
        self,
        lines: list[StereoLine],
        onnx_path: Path = DEFAULT_MODEL,
        meta_path: Path = DEFAULT_META,
        use_beam: bool = False,
        lexicon_path: Path = DEFAULT_LEXICON,
        entropy_kind: str = "shannon",
        lambda_reg: float = 0.015,
        threads: int = 4,
    ):
        self.lines = lines
        self.dz_ref = compute_session_dz_ref(lines)
        self.entropy_kind = entropy_kind
        self.lambda_reg = float(lambda_reg)
        self.use_beam = bool(use_beam)
        self.n_evals = 0

        meta = _safe_load_json(meta_path) if meta_path.exists() else {}
        self.max_steps = int((meta or {}).get("maxSteps", MAX_STEPS_STEREO_V5))
        self.step_ratio = float((meta or {}).get("stepRatio", STEP_RATIO_STEREO))
        self.dec_opts = dict((meta or {}).get("decoder") or {})

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name

        self.lexicon = None
        self._beam_nbest = None
        if self.use_beam:
            from beam_search import WordLexicon, beam_nbest
            if not lexicon_path.exists():
                raise FileNotFoundError(f"Lexicon not found for --use-beam: {lexicon_path}")
            self.lexicon = WordLexicon(lexicon_path)
            self._beam_nbest = beam_nbest

        # Compute baseline active non-blank mass at identity theta=0 to guard against blank collapse
        self._base_nb_mass: float | None = None
        base_lps = self.infer_all(IDENTITY_THETA)
        self._base_nb_mass = float(sum(self._nonblank_mass(lp) for lp in base_lps if lp is not None))

    @staticmethod
    def _nonblank_mass(lp: np.ndarray) -> float:
        p_blank = np.exp(np.clip(lp[:, 0].astype(np.float64), -40.0, 0.0))
        return float(np.clip(1.0 - p_blank, 0.0, 1.0).sum())

    def infer_all(self, theta: np.ndarray) -> list[np.ndarray | None]:
        lps: list[np.ndarray | None] = []
        for ln in self.lines:
            xy, z, dp = transform_line(ln, theta, self.dz_ref)
            feats = extract_stereo_18ch(
                xy, z, ln.t_sec,
                d_page=dp, miss_mm=ln.miss_mm, z_valid=ln.zv,
                z_thresh_mm=ln.z_thresh, step_ratio=self.step_ratio, max_steps=self.max_steps,
            )
            if feats is None or len(feats) < 8:
                lps.append(None)
                continue
            lp = self.sess.run([self.output_name], {self.input_name: feats[None, :, :]})[0][0]
            lps.append(lp)
        return lps

    def _prior_penalty(self, theta: np.ndarray) -> float:
        diff = (theta - IDENTITY_THETA) / PRIOR_SCALES
        return self.lambda_reg * float(np.dot(diff, diff))

    def _entropy_loss(self, lps: list[np.ndarray | None]) -> float:
        """Mean blank-marginalized entropy on active non-blank frames (+ gentle active peakiness & collapse guard)."""
        tot_w = 0.0
        tot_h = 0.0
        tot_hbin = 0.0
        valid_lines = 0
        for lp in lps:
            if lp is None or len(lp) == 0:
                continue
            valid_lines += 1
            lp64 = lp.astype(np.float64)
            p_blank = np.exp(np.clip(lp64[:, 0], -40.0, 0.0))
            q_nb = np.clip(1.0 - p_blank, 0.0, 1.0)
            active = q_nb > 0.08
            if not np.any(active):
                continue
            w = q_nb[active]
            pb = np.clip(p_blank[active], 1e-12, 1.0 - 1e-12)
            qb = np.clip(w, 1e-12, 1.0 - 1e-12)

            nb_lp = lp64[active, 1:]
            nb_max = nb_lp.max(axis=1, keepdims=True)
            nb_lse = nb_max + np.log(np.sum(np.exp(nb_lp - nb_max), axis=1, keepdims=True) + 1e-30)
            cond_lp = nb_lp - nb_lse
            cond_p = np.exp(cond_lp)

            if self.entropy_kind == "tsallis":
                # Tsallis entropy q = 1.5
                h_nb = (1.0 - np.sum(np.power(cond_p, 1.5), axis=1)) / 0.5
            else:
                h_nb = -np.sum(cond_p * cond_lp, axis=1)

            # Binary blank/non-blank sharpness on active frames (helps resolve z_bias!)
            h_bin = -(pb * np.log(pb) + qb * np.log(qb))

            tot_w += float(w.sum())
            tot_h += float(np.dot(w, h_nb))
            tot_hbin += float(np.dot(w, h_bin))

        if valid_lines == 0 or tot_w < 1.0:
            return 10.0

        loss = (tot_h + 0.35 * tot_hbin) / tot_w
        # Smooth blank-collapse guard: penalize if active non-blank character mass collapses far below baseline
        if self._base_nb_mass is not None and self._base_nb_mass > 1.0:
            ratio = tot_w / self._base_nb_mass
            if ratio < 0.72:
                loss += 4.0 * (0.72 - ratio) ** 2
            elif ratio > 1.40:
                loss += 2.0 * (ratio - 1.40) ** 2
        return float(loss)

    def _beam_loss(self, lps: list[np.ndarray | None]) -> float:
        """Negative mean beam-search score per character across all lines in the session."""
        sum_score = 0.0
        sum_chars = 0
        opts = {**self.dec_opts, "width": min(32, int(self.dec_opts.get("width", 48)))}
        for lp in lps:
            if lp is None or len(lp) == 0:
                continue
            nb = self._beam_nbest(lp, self.lexicon, **opts)
            if nb and len(nb[0][1]) > 0:
                sum_score += float(nb[0][0])
                sum_chars += len(nb[0][1])
        if sum_chars == 0:
            return 10.0
        return float(-sum_score / sum_chars)

    def __call__(self, theta: np.ndarray) -> float:
        t = clamp_theta(theta)
        self.n_evals += 1
        lps = self.infer_all(t)
        core = self._beam_loss(lps) if self.use_beam else self._entropy_loss(lps)
        return core + self._prior_penalty(t)


def _coordinate_pattern_search(fn, x0: np.ndarray, max_evals: int = 120, f0: float | None = None) -> tuple[np.ndarray, float]:
    """Zero-dependency derivative-free cyclic coordinate pattern search with step halving."""
    x = clamp_theta(x0)
    best_f = float(fn(x)) if f0 is None else float(f0)
    steps = INIT_STEPS.copy()
    evals = 1 if f0 is None else 0
    for _round in range(5):
        improved_any = False
        for d in OPT_PERM:
            lo, hi = BOUNDS[d]
            step = steps[d]
            for sgn in (1.0, -1.0):
                if evals >= max_evals:
                    return x, best_f
                cand = x.copy()
                cand[d] = float(np.clip(x[d] + sgn * step, lo, hi))
                if abs(cand[d] - x[d]) < 1e-9:
                    continue
                f = float(fn(cand))
                evals += 1
                if f < best_f - 1e-5:
                    x, best_f = cand, f
                    improved_any = True
                    # Continue along winning coordinate direction up to 2 extra steps
                    for _extra in range(2):
                        if evals >= max_evals:
                            return x, best_f
                        cand2 = x.copy()
                        cand2[d] = float(np.clip(x[d] + sgn * step, lo, hi))
                        if abs(cand2[d] - x[d]) < 1e-9:
                            break
                        f2 = float(fn(cand2))
                        evals += 1
                        if f2 < best_f - 1e-5:
                            x, best_f = cand2, f2
                        else:
                            break
                    break
        steps *= 0.55 if improved_any else 0.5
        if np.all(steps < INIT_STEPS * 0.08):
            break
    return x, best_f


def optimize_session(
    obj: SessionTTAObjective,
    optimizer: str = "auto",
    max_evals: int = 140,
) -> tuple[np.ndarray, float, float, str]:
    """Optimize the 5 session parameters starting from identity theta."""
    f0 = float(obj(IDENTITY_THETA))

    use_powell = optimizer == "powell"
    if optimizer == "auto":
        try:
            import scipy.optimize  # noqa: F401
            use_powell = True
        except ImportError:
            use_powell = False

    if use_powell:
        from scipy.optimize import minimize

        # Normalize to u in [-1, 1] and order by OPT_PERM (rot_deg first!) for isotropic Powell search
        perm = np.array(OPT_PERM, dtype=np.int64)
        inv_perm = np.argsort(perm)
        centers = np.array([0.5 * (lo + hi) for lo, hi in BOUNDS], dtype=np.float64)[perm]
        halves = np.array([0.5 * (hi - lo) for lo, hi in BOUNDS], dtype=np.float64)[perm]
        u0 = (IDENTITY_THETA[perm] - centers) / halves

        best_u = u0.copy()
        best_val = f0
        cache = {tuple(np.round(u0, 6)): f0}

        def wrapped(u):
            nonlocal best_u, best_val
            u_c = np.clip(np.asarray(u, dtype=np.float64), -1.0, 1.0)
            key = tuple(np.round(u_c, 6))
            if key in cache:
                return cache[key]
            theta_p = centers + u_c * halves
            val = float(obj(theta_p[inv_perm]))
            cache[key] = val
            if val < best_val:
                best_val = val
                best_u = u_c.copy()
            return val

        res = minimize(
            wrapped,
            u0,
            method="Powell",
            bounds=[(-1.0, 1.0)] * 5,
            options={"maxfev": max(25, int(max_evals - 1)), "xtol": 0.04, "ftol": 1.5e-3},
        )
        u_opt = np.clip(res.x, -1.0, 1.0)
        if float(res.fun) < best_val:
            best_val = float(res.fun)
            best_u = u_opt
        best_theta = clamp_theta((centers + best_u * halves)[inv_perm])
        return best_theta, f0, best_val, "powell"

    best_theta, best_val = _coordinate_pattern_search(obj, IDENTITY_THETA, max_evals=max_evals - 1, f0=f0)
    return best_theta, f0, best_val, "coord"


def _inject_calibration_bias(
    lines: list[StereoLine],
    eps_L_err: float = 0.10,
    rot_deg_err: float = 4.5,
    shear_err: float = 0.10,
    aspect_y_err: float = 0.90,
    z_bias_err: float = 0.40,
) -> tuple[list[StereoLine], np.ndarray]:
    """Corrupt a clean synthetic stereo session with a known session-wide calibration bias.

    Returns (biased_lines, ideal_correction_theta) where applying `transform_line(biased, ideal_theta)`
    mathematically recovers the exact clean trajectory!
    """
    dz_ref = compute_session_dz_ref(lines)
    rad = math.radians(rot_deg_err)
    c, s = math.cos(rad), math.sin(rad)

    biased: list[StereoLine] = []
    for ln in lines:
        x = ln.xy[:, 0].copy()
        y = ln.xy[:, 1].copy()
        z = ln.z.copy()
        dp = ln.d_page.copy() if ln.d_page is not None else None

        cx, cy = float(np.mean(x)), float(np.mean(y))
        xc = x - cx
        yc = y - cy

        # Forward distortion (exact inverse order of transform_line):
        # 1. vertical scale -> 2. shear -> 3. rotation -> 4. pen-length offset & z_bias
        y1 = yc * aspect_y_err
        x1 = xc + shear_err * y1
        x2 = x1 * c - y1 * s + cx
        y2 = x1 * s + y1 * c + cy
        if dp is not None:
            dx0, dy0 = dp[:, 0].copy(), dp[:, 1].copy()
            dp[:, 0] = dx0 * c - dy0 * s
            dp[:, 1] = dx0 * s + dy0 * c
            dL = eps_L_err * ln.L_mm
            x2 = x2 + dL * dp[:, 0]
            y2 = y2 + dL * dp[:, 1]
            z = np.where(ln.zv > 0.5, z + dL * (dp[:, 2] - dz_ref), z)
        z = np.where(ln.zv > 0.5, z + z_bias_err, z)

        biased.append(
            StereoLine(
                xy=np.stack([x2, y2], axis=1),
                z=z,
                zv=ln.zv.copy(),
                t_sec=ln.t_sec.copy(),
                d_page=dp,
                miss_mm=ln.miss_mm.copy() if ln.miss_mm is not None else None,
                L_mm=ln.L_mm,
                z_thresh=ln.z_thresh,
                source_file=ln.source_file,
                line_idx=ln.line_idx,
                ref_text=ln.ref_text,
            )
        )

    ideal_corr = np.array(
        [-eps_L_err, -rot_deg_err, -shear_err, 1.0 / aspect_y_err, -z_bias_err],
        dtype=np.float64,
    )
    return biased, ideal_corr


def run_self_test(args) -> int:
    """Generate a 10-line synthetic stereo session via sim_stereo_v6 with known injected bias,
    run purely unsupervised TTA (zero labels), and report recovered params & before/after greedy CER.
    """
    import pickle
    import loader_v4
    import sim_stereo_v6
    from beam_search import compute_cer_wer

    n_lines = max(5, int(args.self_test_lines))
    idx_path = loader_v4.PACKED / "index.pkl"
    if not idx_path.exists():
        print(f"Error: {idx_path} not found (needed for --self-test drawings).", file=sys.stderr)
        return 1
    with open(idx_path, "rb") as fp:
        dev = pickle.load(fp)["dev"]

    # Pick diverse dev sentences (mix of new_phrases and everyday_stitched)
    pool = list(dev.get("new_phrases", [])) + list(dev.get("everyday_stitched", []))
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(pool))

    clean_lines: list[StereoLine] = []
    for i in order:
        if len(clean_lines) >= n_lines:
            break
        text, draw = pool[int(i)]
        norm_t = normalize_target_text(text)
        if len(norm_t) < 8:
            continue
        sim_stereo_v6.OPT.clear()
        sim = sim_stereo_v6.simulate_stereo_v5(draw, np.random.default_rng(args.seed * 100 + len(clean_lines)), wild=False)
        if sim is None:
            continue
        xy, z, t_sec, d_page, miss_mm, zv, z_thr, _ = sim
        clean_lines.append(
            StereoLine(
                xy=np.asarray(xy, np.float64),
                z=np.asarray(z, np.float64),
                zv=np.asarray(zv, np.float64),
                t_sec=np.asarray(t_sec, np.float64),
                d_page=np.asarray(d_page, np.float64),
                miss_mm=np.asarray(miss_mm, np.float64),
                L_mm=140.0,
                z_thresh=float(z_thr),
                source_file=f"synthetic_{len(clean_lines):02d}.json",
                line_idx=0,
                ref_text=norm_t,
            )
        )

    inj = dict(eps_L_err=0.10, rot_deg_err=4.5, shear_err=0.10, aspect_y_err=0.90, z_bias_err=0.40)
    biased_lines, ideal_corr = _inject_calibration_bias(clean_lines, **inj)

    print(
        f"=== PenTop Session TTA Self-Test ({len(biased_lines)} synthetic sim_stereo_v6 lines, purely unsupervised) ===\n"
        f"Injected calibration bias: eps_L={inj['eps_L_err']:+.3f}, rot_deg={inj['rot_deg_err']:+.2f}, "
        f"shear={inj['shear_err']:+.3f}, aspect_y={inj['aspect_y_err']:.3f}, z_bias={inj['z_bias_err']:+.3f} mm\n"
        f"Exact ideal correction:    eps_L={ideal_corr[0]:+.3f}, rot_deg={ideal_corr[1]:+.2f}, "
        f"shear={ideal_corr[2]:+.3f}, aspect_y={ideal_corr[3]:.3f}, z_bias={ideal_corr[4]:+.3f} mm",
        flush=True,
    )

    obj = SessionTTAObjective(
        biased_lines,
        onnx_path=Path(args.model),
        meta_path=Path(args.meta),
        use_beam=args.use_beam,
        lexicon_path=Path(args.lexicon),
        entropy_kind=args.objective,
        lambda_reg=args.lambda_reg,
        threads=args.threads,
    )

    # Evaluate BEFORE (identity theta=0) — labels used ONLY for reporting CER
    refs = [ln.ref_text for ln in biased_lines]
    lps_before = obj.infer_all(IDENTITY_THETA)
    hyps_before = [greedy_ctc_decode(lp) if lp is not None else "" for lp in lps_before]
    cer_before, wer_before = compute_cer_wer(refs, hyps_before)

    # Also compute clean oracle baseline CER (no bias injected) for reference
    lps_clean = obj.infer_all(ideal_corr)
    hyps_clean = [greedy_ctc_decode(lp) if lp is not None else "" for lp in lps_clean]
    cer_clean, wer_clean = compute_cer_wer(refs, hyps_clean)

    t0 = time.monotonic()
    best_theta, f_before, f_after, used_opt = optimize_session(obj, optimizer=args.optimizer, max_evals=args.max_evals)
    elapsed = time.monotonic() - t0

    lps_after = obj.infer_all(best_theta)
    hyps_after = [greedy_ctc_decode(lp) if lp is not None else "" for lp in lps_after]
    cer_after, wer_after = compute_cer_wer(refs, hyps_after)

    print(
        f"Recovered (unsupervised):  eps_L={best_theta[0]:+.3f}, rot_deg={best_theta[1]:+.2f}, "
        f"shear={best_theta[2]:+.3f}, aspect_y={best_theta[3]:.3f}, z_bias={best_theta[4]:+.3f} mm\n"
        f"Residual error vs ideal:   eps_L={best_theta[0]-ideal_corr[0]:+.3f}, rot_deg={best_theta[1]-ideal_corr[1]:+.2f}, "
        f"shear={best_theta[2]-ideal_corr[2]:+.3f}, aspect_y={best_theta[3]-ideal_corr[3]:+.3f}, z_bias={best_theta[4]-ideal_corr[4]:+.3f} mm\n"
        f"Optimizer: {used_opt} | mode: {'beam' if args.use_beam else args.objective} | evals: {obj.n_evals} | runtime: {elapsed:.2f}s\n"
        f"Objective: {f_before:.4f} -> {f_after:.4f} (delta {f_after - f_before:+.4f})\n"
        f"Greedy CER (unlabeled TTA): {cer_before:.2f}% -> {cer_after:.2f}% (WER {wer_before:.1f}% -> {wer_after:.1f}% | clean oracle CER {cer_clean:.2f}%)",
        flush=True,
    )

    if args.out_params:
        payload = {
            "eps_L": round(float(best_theta[0]), 5),
            "rot_deg": round(float(best_theta[1]), 4),
            "shear": round(float(best_theta[2]), 5),
            "aspect_y": round(float(best_theta[3]), 5),
            "z_bias": round(float(best_theta[4]), 5),
            "lines": len(biased_lines),
            "objective_before": round(float(f_before), 6),
            "objective_after": round(float(f_after), 6),
            "elapsed_s": round(float(elapsed), 3),
            "optimizer": used_opt,
            "mode": "beam" if args.use_beam else args.objective,
            "self_test": {
                "cer_before": round(float(cer_before), 2),
                "cer_after": round(float(cer_after), 2),
                "cer_clean_oracle": round(float(cer_clean), 2),
                "ideal_correction": {k: round(float(v), 5) for k, v in zip(PARAM_NAMES, ideal_corr)},
            },
        }
        Path(args.out_params).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved params to {args.out_params}", flush=True)

    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Per-session unsupervised 5-parameter geometry TTA for PenTop Stereo 3D")
    p.add_argument("session_dir", nargs="?", default="", help="directory of recorded stereo session JSON files")
    p.add_argument("--self-test", action="store_true", help="run 10-line synthetic sim_stereo_v6 bias-recovery test")
    p.add_argument("--self-test-lines", type=int, default=10, help="number of synthetic lines for --self-test")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for --self-test")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="path to stereo ONNX model")
    p.add_argument("--meta", default=str(DEFAULT_META), help="path to stereo model meta JSON")
    p.add_argument("--lexicon", default=str(DEFAULT_LEXICON), help="path to lexicon-50k.json (used with --use-beam)")
    p.add_argument("--use-beam", action="store_true", help="optimize beam-search score/char using beam_search.WordLexicon")
    p.add_argument("--objective", choices=["shannon", "tsallis"], default="shannon", help="CTC non-blank entropy objective (ignored if --use-beam)")
    p.add_argument("--lambda-reg", type=float, default=0.015, help="quadratic prior weight pulling theta toward identity")
    p.add_argument("--optimizer", choices=["auto", "powell", "coord"], default="auto", help="derivative-free optimizer")
    p.add_argument("--max-evals", type=int, default=140, help="max objective evaluations")
    p.add_argument("--threads", type=int, default=4, help="ONNX Runtime CPU intra-op threads")
    p.add_argument("--min-lines", type=int, default=5, help="minimum lines K required for session TTA (never per-line)")
    p.add_argument("--day", default="", help="optional YYYY-MM-DD filter")
    p.add_argument("--session", default="", help="optional calibration/session ID filter")
    p.add_argument("--include-slipped", action="store_true", help="include offTrack/slipped takes")
    p.add_argument("--out-params", default="", help="write recovered 5-param JSON report to this path")
    p.add_argument("--apply-out", default="", help="optional output directory to write transformed session JSON copies")
    args = p.parse_args()

    if args.self_test:
        return run_self_test(args)

    if not args.session_dir:
        p.error("Provide a session_dir of stereo JSON files, or pass --self-test.")

    src_dir = Path(args.session_dir).resolve()
    if args.apply_out:
        dst_dir = Path(args.apply_out).resolve()
        if dst_dir == src_dir:
            print("Error: --apply-out must differ from session_dir (originals are never overwritten).", file=sys.stderr)
            return 2

    lines, loaded_files = load_session_dir(
        src_dir,
        filter_day=args.day,
        filter_session=args.session,
        include_slipped=args.include_slipped,
    )
    if len(lines) < args.min_lines:
        print(
            f"Error: found only {len(lines)} valid stereo line(s) in {src_dir} (need >= {args.min_lines}; session TTA never fits per-line).",
            file=sys.stderr,
        )
        return 1

    obj = SessionTTAObjective(
        lines,
        onnx_path=Path(args.model),
        meta_path=Path(args.meta),
        use_beam=args.use_beam,
        lexicon_path=Path(args.lexicon),
        entropy_kind=args.objective,
        lambda_reg=args.lambda_reg,
        threads=args.threads,
    )

    t0 = time.monotonic()
    best_theta, f_before, f_after, used_opt = optimize_session(obj, optimizer=args.optimizer, max_evals=args.max_evals)
    elapsed = time.monotonic() - t0

    payload = {
        "eps_L": round(float(best_theta[0]), 5),
        "rot_deg": round(float(best_theta[1]), 4),
        "shear": round(float(best_theta[2]), 5),
        "aspect_y": round(float(best_theta[3]), 5),
        "z_bias": round(float(best_theta[4]), 5),
        "lines": len(lines),
        "objective_before": round(float(f_before), 6),
        "objective_after": round(float(f_after), 6),
        "elapsed_s": round(float(elapsed), 3),
        "optimizer": used_opt,
        "mode": "beam" if args.use_beam else args.objective,
    }
    print(
        f"Session TTA ({len(lines)} lines across {len(loaded_files)} files, {used_opt}, {payload['mode']}, {elapsed:.2f}s, {obj.n_evals} evals):\n"
        f"  eps_L={payload['eps_L']:+.4f}  rot_deg={payload['rot_deg']:+.2f}  shear={payload['shear']:+.4f}  "
        f"aspect_y={payload['aspect_y']:.4f}  z_bias={payload['z_bias']:+.4f} mm\n"
        f"  objective: {f_before:.4f} -> {f_after:.4f} (delta {f_after - f_before:+.4f})",
        flush=True,
    )

    if args.out_params:
        out_p = Path(args.out_params)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote TTA params -> {out_p}", flush=True)

    if args.apply_out:
        dst_dir = Path(args.apply_out)
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src_path, orig_obj in loaded_files:
            transformed = apply_theta_to_json_obj(orig_obj, best_theta, obj.dz_ref, payload)
            (dst_dir / src_path.name).write_text(json.dumps(transformed), encoding="utf-8")
        print(f"Wrote {len(loaded_files)} transformed session file(s) -> {dst_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
