"""
3D PenTop-ifier Physics Simulator & Shared Continuous-Ink Feature Extractor.

Converts clean human online handwriting strokes (x, y, eos) at 100 Hz into
realistic blind PenTop camera-observed trajectories:
  1. Synthesizes smooth, realistic in-air pen-lift transitions (1-4 mm vertical
     bump + ballistic minimum-jerk arc) instead of teleporting between strokes,
     so the model learns to read CONTINUOUS ink without hard pen-up cuts!
  2. Applies 3D pen kinematics: blend of finger-pivoting (knuckle fulcrum,
     partial top inversion/attenuation) + arm translation, randomized shaft-angle
     estimation error, camera elevation foreshortening (15-65 deg), roll, slant,
     tracking jitter, occasional frame dropouts, and variable camera FPS (24-60Hz).
  3. Extracts 8 scale- and position-invariant kinematic features per uniform
     arc-length step (EXACTLY mirrored in js/neural-recognizer.js for 1:1 parity!).
"""
import math
import numpy as np


def _minimum_jerk_arc(p0, p1, n_steps, lift_bump_y):
    """Smooth ballistic in-air transition from p0 -> p1 with small upward camera lift bump."""
    u = np.linspace(0.0, 1.0, n_steps + 2, dtype=np.float32)[1:-1]
    # Minimum-jerk s-curve: 10u^3 - 15u^4 + 6u^5
    s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    x = p0[0] + (p1[0] - p0[0]) * s
    # Upward lift in image coords = negative y (sin(pi * u) arch)
    y = p0[1] + (p1[1] - p0[1]) * s - lift_bump_y * np.sin(np.pi * u)
    return np.stack([x, y], axis=1)


def strokes_to_continuous_trajectory(drawing_xy_eos: np.ndarray, rng: np.random.Generator, augment: bool = True):
    """
    Input: drawing_xy_eos shape (N, 3) with columns [x, y, eos] at ~100 Hz.
      - Coordinates: x right, y down (BRUSH native orientation).
      - eos == 1 marks end of a pen-down stroke.
    Output:
      - xy: (M, 2) continuous trajectory INCLUDING smooth in-air pen transitions
      - t_sec: (M,) timestamps in seconds
      - pen_down: (M,) float32 in {0.0, 1.0}
    """
    if len(drawing_xy_eos) < 4:
        return None

    pts = drawing_xy_eos[:, :2].astype(np.float32)
    eos = drawing_xy_eos[:, 2].astype(np.float32)

    # Split into discrete pen-down strokes
    strokes = []
    start = 0
    for i in range(len(pts)):
        if eos[i] >= 0.5 or i == len(pts) - 1:
            seg = pts[start : i + 1]
            if len(seg) >= 1:
                strokes.append(seg)
            start = i + 1
    if not strokes:
        return None

    # Robust line height H (scale reference for realistic lift bumps & noise)
    all_y = pts[:, 1]
    q10, q90 = np.percentile(all_y, [10, 90])
    H = float(max(8.0, q90 - q10))

    # Build continuous trajectory with smooth in-air arcs between strokes
    # Real pen lifts: 1-3.5 mm (~0.12-0.45 * letter height in camera projection)
    lift_scale = rng.uniform(0.08, 0.42) if augment else 0.22
    air_speed_factor = rng.uniform(1.8, 3.6) if augment else 2.4

    # Estimate typical on-paper speed per 10ms tick
    diffs = []
    for st in strokes:
        if len(st) > 1:
            d = np.linalg.norm(np.diff(st, axis=0), axis=1)
            diffs.append(d)
    med_step = float(np.median(np.concatenate(diffs))) if diffs else max(1.0, H * 0.05)
    med_step = max(med_step, H * 0.015)

    out_xy = []
    out_down = []
    for si, st in enumerate(strokes):
        out_xy.append(st)
        out_down.append(np.ones(len(st), dtype=np.float32))
        if si < len(strokes) - 1:
            p0 = st[-1]
            p1 = strokes[si + 1][0]
            dist = float(np.linalg.norm(p1 - p0))
            n_air = int(np.clip(round(dist / (med_step * air_speed_factor)), 2, 24))
            # Larger horizontal jump (e.g. between words) -> slightly higher lift
            lift_bump = H * lift_scale * np.clip(0.65 + 0.35 * (dist / H), 0.5, 1.5)
            arc = _minimum_jerk_arc(p0, p1, n_air, lift_bump)
            out_xy.append(arc)
            out_down.append(np.zeros(n_air, dtype=np.float32))

    xy = np.concatenate(out_xy, axis=0)
    pen_down = np.concatenate(out_down, axis=0)
    t_sec = np.arange(len(xy), dtype=np.float32) * 0.01  # 100 Hz base clock
    return xy, t_sec, pen_down, H


def simulate_pentop_distortions(
    xy: np.ndarray,
    t_sec: np.ndarray,
    pen_down: np.ndarray,
    H: float,
    rng: np.random.Generator,
    mode: str = "train",
):
    """
    Apply realistic blind PenTop camera + 3D grip + tracker physics distortions:
      - Random writing slant / aspect / rotation (camera roll)
      - 3D finger-pivot residual (slight high-frequency attenuation/lag from lever projection error)
      - Residual vertical foreshortening mismatch (camera angle calibration error ±25%)
      - Downsample from 100 Hz to realistic webcam frame rate (24-50 fps) with jitter
      - Tracking noise + optional short dropout interpolated gap
      - Mild zero-phase Gaussian smoothing (matching kinematics.js sigma=0.55)
    """
    xy = xy.copy()
    M = len(xy)
    if M < 4:
        return xy, t_sec, pen_down

    # Center before affine transforms
    cx = float(np.mean(xy[:, 0]))
    cy = float(np.median(xy[:, 1]))
    xy[:, 0] -= cx
    xy[:, 1] -= cy

    if mode == "train":
        # 1. Writer slant / shear + aspect ratio variation (also covers uncalibrated camera angle!)
        shear = rng.uniform(-0.28, 0.28)
        scale_x = rng.uniform(0.78, 1.28)
        scale_y = rng.uniform(0.62, 1.38)  # residual camera elevation foreshortening error
        roll_deg = rng.uniform(-9.0, 9.0)  # camera tilt / notebook skew
        rad = math.radians(roll_deg)
        c, s = math.cos(rad), math.sin(rad)

        x_s = xy[:, 0] * scale_x + xy[:, 1] * shear
        y_s = xy[:, 1] * scale_y
        xy[:, 0] = c * x_s - s * y_s
        xy[:, 1] = s * x_s + c * y_s

        # 2. Smooth low-frequency baseline drift (hand/wrist shifting across notebook)
        if rng.random() < 0.7:
            u = np.linspace(0.0, 1.0, M, dtype=np.float32)
            drift = H * rng.uniform(-0.18, 0.18) * np.sin(np.pi * u * rng.uniform(0.5, 1.8) + rng.uniform(0, 6.28))
            xy[:, 1] += drift

        # 3. 3D lever-angle estimation residual (subtle correlated shaft-angle noise + slight finger-scale damping)
        if rng.random() < 0.85:
            # Random low-pass correlated noise simulating ±0.4°..1.2° barrel-angle noise
            noise_amp = H * rng.uniform(0.015, 0.075)
            raw_n = rng.normal(0.0, noise_amp, size=(M, 2)).astype(np.float32)
            # Smooth correlated noise across 5 samples (50ms)
            k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
            raw_n[:, 0] = np.convolve(raw_n[:, 0], k, mode="same")
            raw_n[:, 1] = np.convolve(raw_n[:, 1], k, mode="same")
            xy += raw_n

        # 4. Downsample from 100 Hz -> random camera FPS (24..50 fps) with capture jitter
        fps = rng.uniform(24.0, 50.0)
        dt_cam = 1.0 / fps
        t_end = float(t_sec[-1])
        n_frames = max(8, int(t_end / dt_cam))
        t_cam = np.linspace(0.0, t_end, n_frames, dtype=np.float32)
        if n_frames > 4:
            jitter = rng.uniform(-0.18 * dt_cam, 0.18 * dt_cam, size=n_frames).astype(np.float32)
            jitter[0] = 0.0
            jitter[-1] = 0.0
            t_cam = np.sort(np.clip(t_cam + jitter, 0.0, t_end))

        x_cam = np.interp(t_cam, t_sec, xy[:, 0]).astype(np.float32)
        y_cam = np.interp(t_cam, t_sec, xy[:, 1]).astype(np.float32)
        down_cam = (np.interp(t_cam, t_sec, pen_down) >= 0.5).astype(np.float32)
        xy = np.stack([x_cam, y_cam], axis=1)
        t_sec = t_cam
        pen_down = down_cam

        # 5. High-frequency per-frame tracker pixel noise
        if rng.random() < 0.9:
            px_noise = H * rng.uniform(0.006, 0.042)
            xy += rng.normal(0.0, px_noise, size=xy.shape).astype(np.float32)

        # 6. Occasional 1-3 frame tracking dropout (linearly bridged)
        if len(xy) > 20 and rng.random() < 0.35:
            n_drops = rng.integers(1, 3)
            for _ in range(n_drops):
                idx = int(rng.integers(3, len(xy) - 5))
                span = int(rng.integers(1, 4))
                p_a = xy[idx - 1]
                p_b = xy[min(len(xy) - 1, idx + span)]
                for j in range(span):
                    w = (j + 1) / (span + 1)
                    xy[idx + j] = (1.0 - w) * p_a + w * p_b

        # 7. Mild zero-phase smoothing matching kinematics.js (sigma ~ 0.55 frames)
        if rng.random() < 0.75 and len(xy) >= 5:
            sigma = rng.uniform(0.4, 0.85)
            r = 2
            ks = np.arange(-r, r + 1, dtype=np.float32)
            kern = np.exp(-(ks * ks) / (2.0 * sigma * sigma))
            kern /= kern.sum()
            xy[:, 0] = np.convolve(np.pad(xy[:, 0], r, mode="edge"), kern, mode="valid")
            xy[:, 1] = np.convolve(np.pad(xy[:, 1], r, mode="edge"), kern, mode="valid")
    else:
        # Clean realistic 30 fps PenTop validation (fixed mild realistic camera noise, no extreme warp)
        dt_cam = 1.0 / 30.0
        t_end = float(t_sec[-1])
        n_frames = max(8, int(t_end / dt_cam))
        t_cam = np.linspace(0.0, t_end, n_frames, dtype=np.float32)
        x_cam = np.interp(t_cam, t_sec, xy[:, 0]).astype(np.float32)
        y_cam = np.interp(t_cam, t_sec, xy[:, 1]).astype(np.float32)
        down_cam = (np.interp(t_cam, t_sec, pen_down) >= 0.5).astype(np.float32)
        xy = np.stack([x_cam, y_cam], axis=1)
        t_sec = t_cam
        pen_down = down_cam
        if mode == "val_noisy":
            xy += rng.normal(0.0, H * 0.025, size=xy.shape).astype(np.float32)

    return xy, t_sec, pen_down


def extract_continuous_features(
    xy: np.ndarray,
    t_sec: np.ndarray,
    pen_down: np.ndarray | None = None,
    step_ratio: float = 0.14,
    max_steps: int = 384,
):
    """
    SHARED FEATURE EXTRACTOR (1:1 identical math in js/neural-recognizer.js!).

    Takes a continuous 2D line trajectory xy (N, 2) + timestamps t_sec (N,),
    normalizes by robust vertical writing scale H, resamples at uniform spatial
    arc-length step `step_ratio * H`, and returns:
      features: float32 (T, 8):
        0: dx / H                   (local horizontal delta)
        1: dy / H                   (local vertical delta)
        2: clip((y - y_med) / H, -2.5, 2.5)  (vertical height relative to line core)
        3: cos(theta)               (unit tangent X)
        4: sin(theta)               (unit tangent Y)
        5: cos(d_theta)             (turning cosine: +1 straight, -1 sharp reversal)
        6: sin(d_theta)             (turning sine: CW vs CCW curvature!)
        7: clip(log1p(speed / med_speed), 0, 3) / 3  (normalized speed — spikes during lifts!)
      pen_down_resampled: float32 (T,) or None
    """
    xy = np.asarray(xy, dtype=np.float32)
    t_sec = np.asarray(t_sec, dtype=np.float32)
    N = len(xy)
    if N < 3:
        return None, None

    # Robust vertical scale H (immune to single outlier spikes)
    y_vals = xy[:, 1]
    y_med = float(np.median(y_vals))
    q10, q90 = np.percentile(y_vals, [10, 90])
    H = float(q90 - q10)
    if H < 1e-5:
        x_span = float(np.max(xy[:, 0]) - np.min(xy[:, 0]))
        H = max(1e-4, x_span * 0.15)

    # Compute raw instantaneous speed per segment BEFORE spatial resampling!
    dxy = np.diff(xy, axis=0)
    seg_len = np.hypot(dxy[:, 0], dxy[:, 1]).astype(np.float32)
    dt = np.maximum(1e-3, np.diff(t_sec)).astype(np.float32)
    seg_speed = seg_len / dt
    # Assign speed to each original vertex
    v_speed = np.empty(N, dtype=np.float32)
    v_speed[0] = seg_speed[0]
    v_speed[1:] = seg_speed

    # Cumulative arc length
    cum_s = np.concatenate([np.zeros(1, dtype=np.float32), np.cumsum(seg_len, dtype=np.float32)])
    total_s = float(cum_s[-1])
    if total_s < H * 0.1:
        return None, None

    target_step = max(H * step_ratio, total_s / max_steps)
    n_steps = int(np.clip(round(total_s / target_step) + 1, 16, max_steps))
    s_grid = np.linspace(0.0, total_s, n_steps, dtype=np.float32)

    rx = np.interp(s_grid, cum_s, xy[:, 0]).astype(np.float32)
    ry = np.interp(s_grid, cum_s, xy[:, 1]).astype(np.float32)
    rspeed = np.interp(s_grid, cum_s, v_speed).astype(np.float32)
    rdown = None
    if pen_down is not None:
        rdown = (np.interp(s_grid, cum_s, pen_down.astype(np.float32)) >= 0.5).astype(np.float32)

    # Compute finite differences on resampled curve
    dx = np.zeros(n_steps, dtype=np.float32)
    dy = np.zeros(n_steps, dtype=np.float32)
    dx[1:] = rx[1:] - rx[:-1]
    dy[1:] = ry[1:] - ry[:-1]
    dx[0] = dx[1]
    dy[0] = dy[1]

    mag = np.maximum(1e-6, np.hypot(dx, dy)).astype(np.float32)
    cos_t = dx / mag
    sin_t = dy / mag

    # Turning angle delta_theta between consecutive tangents
    cos_dt = np.ones(n_steps, dtype=np.float32)
    sin_dt = np.zeros(n_steps, dtype=np.float32)
    cos_dt[1:] = np.clip(cos_t[:-1] * cos_t[1:] + sin_t[:-1] * sin_t[1:], -1.0, 1.0)
    sin_dt[1:] = np.clip(cos_t[:-1] * sin_t[1:] - sin_t[:-1] * cos_t[1:], -1.0, 1.0)

    # Normalize speed by line's median speed
    pos_speeds = rspeed[rspeed > 1e-6]
    med_speed = float(np.median(pos_speeds)) if len(pos_speeds) > 0 else 1.0
    speed_feat = np.clip(np.log1p(rspeed / max(1e-6, med_speed)), 0.0, 3.0) / 3.0

    # Normalize deltas & relative Y
    dx_norm = np.clip(dx / H, -2.0, 2.0)
    dy_norm = np.clip(dy / H, -2.0, 2.0)
    y_rel = np.clip((ry - y_med) / H, -2.5, 2.5)

    feats = np.stack(
        [dx_norm, dy_norm, y_rel, cos_t, sin_t, cos_dt, sin_dt, speed_feat],
        axis=1,
    ).astype(np.float32)

    return feats, rdown
