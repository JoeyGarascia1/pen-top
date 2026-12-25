"""Dual-Camera Stereo 3D Physics Simulator + Plug-in for ml/train_v4.py.

Models the exact noise, latency, and occlusion profile of our MacBook (30 fps) + iPhone USB-C (60 fps)
StereoReconstructor (verified against js/test-stereo.mjs):
  - Azimuth separation 38°-88° (condition factor 1/sin(alpha))
  - Realistic XY (0.3-1.2 mm) & Z (0.18-0.65 mm) triangulation noise + correlated tremor
  - Residual rolling-shutter + ±2 ms sync jitter (velocity-coupled XY shear)
  - Paper-plane normal tilt error (±0.5° -> mild Z ramp) & ±8% pen-length calibration scale error
  - Random 5-12% 1-camera occlusion fallback spans (z_valid=0, z_mm=0, mild XY fallback drift)
  - 0.65-frame zero-phase smoothing matching StereoReconstructor.reconstructSeries()
  - Exact ground-truth pen-down auxiliary target for multi-task CTC + pen supervision!
"""
import math
import numpy as np
from pentop_physics_v2 import strokes_to_3d_nib_trajectory, _smooth_1d, apply_spec_augment
from features_stereo import F_STEREO, MAX_STEPS_STEREO, extract_stereo_12ch

IN_FEATURES = F_STEREO
MAX_STEPS = MAX_STEPS_STEREO

EVAL_VIEWS = [
    ("stereo-std", dict(wild=False), True),
    ("stereo-wild", dict(wild=True), True),
]


def _smooth_zero_phase(arr: np.ndarray, sigma: float = 0.65) -> np.ndarray:
    if len(arr) < 5 or sigma < 0.25:
        return arr.copy()
    return _smooth_1d(arr.astype(np.float32), sigma).astype(np.float64)


def simulate_stereo_nib(draw, rng: np.random.Generator, wild: bool = True):
    """Convert raw tablet drawing (N, 3) [x, y, eos] into noisy reconstructed stereo 3D nib stream."""
    nib = strokes_to_3d_nib_trajectory(np.asarray(draw, np.float32), rng, augment=wild)
    if nib is None:
        return None
    xyz, t_100hz, down_100hz, h0 = nib

    U = (lambda a, b: 0.5 * (a + b)) if not wild else (lambda a, b: float(rng.uniform(a, b)))

    # Realistic handwriting scale (4.5 - 14.5 mm), slant, aspect, and subtle baseline curve
    h = 8.0 if not wild else float(np.clip(8.0 * math.exp(rng.normal(0.0, 0.30)), 4.0, 15.0))
    scale = h / max(1e-3, h0)
    x = xyz[:, 0].astype(np.float64) * scale
    y = xyz[:, 1].astype(np.float64) * scale
    z = xyz[:, 2].astype(np.float64) * (1.0 if not wild else U(0.80, 1.35))

    if wild:
        x = x * U(0.82, 1.22) + y * U(-0.26, 0.26)
        y = y * U(0.78, 1.22)
        if rng.random() < 0.65:
            u = np.linspace(0.0, 1.0, len(x))
            y = y + h * U(-0.16, 0.16) * np.sin(np.pi * u * U(0.5, 1.8) + U(0.0, 6.28))

    # Realistic variable writing speed -> resample to iPhone 60 fps (or 30-60 fps in wild)
    speed_mult = 1.0 if not wild else U(0.70, 1.55)
    t_total = float(t_100hz[-1]) * speed_mult
    fps = 60.0 if not wild else (60.0 if rng.random() < 0.72 else U(28.0, 58.0))
    n = max(12, int(round(t_total * fps)))
    tc = np.linspace(0.0, t_total, n)
    if wild:
        tc = np.sort(np.clip(tc + rng.uniform(-0.04, 0.04, n) / fps, 0.0, t_total))

    t_scaled = t_100hz.astype(np.float64) * speed_mult
    x60 = np.interp(tc, t_scaled, x)
    y60 = np.interp(tc, t_scaled, y)
    z60 = np.interp(tc, t_scaled, z)
    down60 = (np.interp(tc, t_scaled, down_100hz.astype(np.float64)) >= 0.5).astype(np.float32)

    # Stereo rig geometry factor: alpha in [38°, 88°] -> kappa = 1 / sin(alpha)
    alpha_deg = 65.0 if not wild else U(38.0, 88.0)
    geom_mult = math.sin(math.radians(65.0)) / max(0.35, math.sin(math.radians(alpha_deg)))

    # Pen-length calibration error (±8%): slightly scales Z/H and XY uniformly
    len_err = 1.0 if not wild else U(0.92, 1.08)
    x60 *= len_err
    y60 *= len_err
    z60 *= len_err

    # Residual sync lag + rolling-shutter velocity shear (±2.2 ms)
    dt_lag = 0.0 if not wild else float(rng.normal(0.0, 0.0018))
    if dt_lag != 0.0 and n >= 3:
        tc_mono = np.cumsum(np.r_[0.0, np.maximum(1e-4, np.diff(tc))])
        vx = np.gradient(x60, tc_mono)
        vy = np.gradient(y60, tc_mono)
        x60 = x60 + vx * dt_lag
        y60 = y60 + vy * dt_lag

    # Paper-plane tilt & offset residual (±0.5° across page + ±0.35 mm Z bias)
    if wild:
        z60 = z60 + x60 * math.tan(math.radians(U(-0.55, 0.55))) + y60 * math.tan(math.radians(U(-0.55, 0.55))) + U(-0.35, 0.35)

    # Triangulation white noise + slow correlated tracking tremor
    xy_std = (0.58 if not wild else U(0.30, 1.15)) * geom_mult
    z_std = (0.34 if not wild else U(0.18, 0.65)) * geom_mult
    x60 = x60 + rng.normal(0.0, xy_std, n)
    y60 = y60 + rng.normal(0.0, xy_std, n)
    z60 = z60 + rng.normal(0.0, z_std, n)

    if wild:
        trem_xy = U(0.0, 0.45) * geom_mult
        trem_z = U(0.0, 0.30) * geom_mult
        x60 = x60 + _smooth_1d(rng.normal(0, 1, n).astype(np.float32), 7.0) * trem_xy * 3.5
        y60 = y60 + _smooth_1d(rng.normal(0, 1, n).astype(np.float32), 7.0) * trem_xy * 3.5
        z60 = z60 + _smooth_1d(rng.normal(0, 1, n).astype(np.float32), 9.0) * trem_z * 3.5

    # Simulate 5-12% brief 1-camera occlusion fallback spans (z_valid=0, z=0, ~0.8 mm smooth XY drift)
    z_valid = np.ones(n, dtype=np.float64)
    if wild and n > 28 and rng.random() < 0.55:
        n_occ = int(rng.integers(1, 3))
        for _ in range(n_occ):
            span = int(rng.integers(4, min(20, max(5, n // 5))))
            s0 = int(rng.integers(2, max(3, n - span - 2)))
            z_valid[s0 : s0 + span] = 0.0
            z60[s0 : s0 + span] = 0.0
            arc = np.sin(np.linspace(0.0, np.pi, span))
            x60[s0 : s0 + span] += arc * rng.normal(0.0, 0.75)
            y60[s0 : s0 + span] += arc * rng.normal(0.0, 0.75)

    # Occasional brief both-camera dropout (1-4 frames removed cleanly)
    if wild and n > 30 and rng.random() < 0.25:
        s0 = int(rng.integers(4, n - 8))
        dlen = int(rng.integers(1, 5))
        keep = np.ones(n, dtype=bool)
        keep[s0 : s0 + dlen] = False
        x60, y60, z60, z_valid, tc, down60 = x60[keep], y60[keep], z60[keep], z_valid[keep], tc[keep], down60[keep]

    # Match StereoReconstructor.reconstructSeries() 0.65-frame zero-phase smoothing
    x60 = _smooth_zero_phase(x60, 0.65)
    y60 = _smooth_zero_phase(y60, 0.65)
    z_sm = _smooth_zero_phase(z60, 0.65)
    z60 = np.where(z_valid > 0.5, z_sm, 0.0)

    z_thresh = 1.0 if not wild else float(np.clip(2.4 * z_std, 0.85, 2.2))
    return np.stack([x60, y60], axis=1), z60, tc, z_valid, z_thresh, down60


def train_sample(draw, rng: np.random.Generator):
    sim = simulate_stereo_nib(draw, rng, wild=True)
    if sim is None:
        return None
    xy, z, t_sec, zv, z_thr, down = sim
    res = extract_stereo_12ch(xy, z, t_sec, z_valid=zv, z_thresh_mm=z_thr, max_steps=MAX_STEPS, return_clock=True)
    if res[0] is None:
        return None
    f, cum, g = res
    pen_target = (np.interp(g, cum, down.astype(np.float64)) >= 0.5).astype(np.float32)
    f = apply_spec_augment(f, rng)
    return f, pen_target


def eval_sample(draw, seed: int, wild: bool = False):
    rng = np.random.default_rng(seed)
    sim = simulate_stereo_nib(draw, rng, wild=wild)
    if sim is None:
        return None
    xy, z, t_sec, zv, z_thr, _ = sim
    return extract_stereo_12ch(xy, z, t_sec, z_valid=zv, z_thresh_mm=z_thr, max_steps=MAX_STEPS)
