"""
PenTop v3 — 11-Feature End-to-End Shaft-Aware 3D Physics Simulator.

Extends v2's 8 continuous trajectory features with 3 direct camera-observed
shaft-kinematics channels (1:1 identical math in js/neural-worker.js!):
  ch 0..7: [dx/H, dy/H, y_rel, cos_t, sin_t, cos_dt, sin_dt, speed]
  ch 8:    clip((ux - ux_med) * 4.0, -2, 2)    (relative horizontal shaft tilt)
  ch 9:    clip((uy - uy_med) * 4.0, -2, 2)    (relative vertical shaft tilt)
  ch 10:   clip(d_theta_shaft * 5.0, -2, 2)    (shaft angular velocity!)

Crucial training distribution upgrade:
  Samples L_est across the FULL [0.0x, 1.55x] range (including raw pen-top L=0.0x
  and severely under-estimated L=0.4x-0.6x where v2 hit a 58% CER cliff!), teaching
  the 12-block Conv1D to fuse pen-top motion + raw shaft tilt end-to-end!
"""
import math
import numpy as np

from pentop_physics_v2 import strokes_to_3d_nib_trajectory, _smooth_1d, apply_spec_augment


def extract_11ch_features(
    xy: np.ndarray,
    t_sec: np.ndarray,
    shaft_u: np.ndarray | None = None,
    pen_down: np.ndarray | None = None,
    step_ratio: float = 0.19,
    max_steps: int = 288,
):
    """1:1 Python mirror of `extractContinuousFeatures(..., inFeatures=11)` in js/neural-worker.js."""
    xy = np.asarray(xy, dtype=np.float32)
    t_sec = np.asarray(t_sec, dtype=np.float32)
    N = len(xy)
    if N < 4:
        return None, None

    has_shaft = shaft_u is not None and len(shaft_u) == N
    if has_shaft:
        uxs = np.asarray(shaft_u[:, 0], dtype=np.float32)
        uys = np.asarray(shaft_u[:, 1], dtype=np.float32)
    else:
        uxs = np.zeros(N, dtype=np.float32)
        uys = np.ones(N, dtype=np.float32)

    y_vals = xy[:, 1]
    if pen_down is not None and np.sum(pen_down >= 0.5) >= max(8, int(N * 0.25)):
        scale_ys = y_vals[pen_down >= 0.5]
    else:
        scale_ys = y_vals
    y_med = float(np.median(scale_ys))
    q10, q90 = np.percentile(scale_ys, [10, 90])
    H = float(q90 - q10)
    if H < 1e-5:
        H = max(1e-4, float(xy[:, 0].max() - xy[:, 0].min()) * 0.15)

    dxy = np.diff(xy, axis=0)
    seg_len = np.hypot(dxy[:, 0], dxy[:, 1]).astype(np.float32)
    dt = np.maximum(1e-3, np.diff(t_sec)).astype(np.float32)
    seg_speed = seg_len / dt
    v_speed = np.empty(N, dtype=np.float32)
    v_speed[0] = seg_speed[0]
    v_speed[1:] = seg_speed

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
    rux = np.interp(s_grid, cum_s, uxs).astype(np.float32)
    ruy = np.interp(s_grid, cum_s, uys).astype(np.float32)
    rdown = None
    if pen_down is not None:
        rdown = (np.interp(s_grid, cum_s, pen_down.astype(np.float32)) >= 0.5).astype(np.float32)

    dx = np.zeros(n_steps, dtype=np.float32)
    dy = np.zeros(n_steps, dtype=np.float32)
    dx[1:] = rx[1:] - rx[:-1]
    dy[1:] = ry[1:] - ry[:-1]
    dx[0] = dx[1]
    dy[0] = dy[1]

    mag = np.maximum(1e-6, np.hypot(dx, dy)).astype(np.float32)
    cos_t = dx / mag
    sin_t = dy / mag

    cos_dt = np.ones(n_steps, dtype=np.float32)
    sin_dt = np.zeros(n_steps, dtype=np.float32)
    cos_dt[1:] = np.clip(cos_t[:-1] * cos_t[1:] + sin_t[:-1] * sin_t[1:], -1.0, 1.0)
    sin_dt[1:] = np.clip(cos_t[:-1] * sin_t[1:] - sin_t[:-1] * cos_t[1:], -1.0, 1.0)

    pos_speeds = rspeed[rspeed > 1e-6]
    med_speed = float(np.median(pos_speeds)) if len(pos_speeds) > 0 else 1.0
    speed_feat = np.clip(np.log1p(rspeed / max(1e-6, med_speed)), 0.0, 3.0) / 3.0

    dx_norm = np.clip(dx / H, -2.0, 2.0)
    dy_norm = np.clip(dy / H, -2.0, 2.0)
    y_rel = np.clip((ry - y_med) / H, -2.5, 2.5)

    if has_shaft:
        ux_med = float(np.median(rux))
        uy_med = float(np.median(ruy))
        sh_x = np.clip((rux - ux_med) * 4.0, -2.0, 2.0)
        sh_y = np.clip((ruy - uy_med) * 4.0, -2.0, 2.0)
        thetas = np.arctan2(rux, ruy)
        dth = np.zeros(n_steps, dtype=np.float32)
        raw_d = thetas[1:] - thetas[:-1]
        raw_d = (raw_d + np.pi) % (2.0 * np.pi) - np.pi
        dth[1:] = np.clip(raw_d * 5.0, -2.0, 2.0)
        dth[0] = dth[1]
    else:
        sh_x = np.zeros(n_steps, dtype=np.float32)
        sh_y = np.zeros(n_steps, dtype=np.float32)
        dth = np.zeros(n_steps, dtype=np.float32)

    feats = np.stack(
        [dx_norm, dy_norm, y_rel, cos_t, sin_t, cos_dt, sin_dt, speed_feat, sh_x, sh_y, dth],
        axis=1,
    ).astype(np.float32)
    return feats, rdown


def simulate_3d_pentop_v3(
    xyz: np.ndarray,
    t_sec: np.ndarray,
    pen_down: np.ndarray,
    letter_h_mm: float,
    rng: np.random.Generator,
    mode: str = "train",
    fixed_lever_mult: float | None = None,
    fixed_finger_blend: float | None = None,
):
    """Returns (xy_rec, t_cam, shaft_u_cam, down_cam) with explicit camera-observed unit shaft vector!"""
    M = len(xyz)
    x = xyz[:, 0].copy()
    y = xyz[:, 1].copy()
    z = xyz[:, 2].copy()

    is_train = mode == "train"
    if is_train:
        shear = float(rng.uniform(-0.28, 0.28))
        sx = float(rng.uniform(0.80, 1.25))
        sy = float(rng.uniform(0.75, 1.25))
        x = x * sx + y * shear
        y = y * sy
        if rng.random() < 0.7:
            u = np.linspace(0.0, 1.0, M, dtype=np.float32)
            y += letter_h_mm * float(rng.uniform(-0.18, 0.18)) * np.sin(
                np.pi * u * float(rng.uniform(0.5, 1.8)) + float(rng.uniform(0, 6.28))
            )

    L_pen = float(rng.uniform(125.0, 160.0) if is_train else 140.0)
    L_grip = float(rng.uniform(28.0, 46.0) if is_train else 36.0)
    finger_blend = (
        fixed_finger_blend
        if fixed_finger_blend is not None
        else float(rng.uniform(0.10, 0.90) if is_train else 0.60)
    )
    wrist_sigma = float(rng.uniform(10.0, 22.0) if is_train else 15.0)

    x_arm = _smooth_1d(x, wrist_sigma)
    y_arm = _smooth_1d(y, wrist_sigma)
    dx_f = (x - x_arm) * finger_blend
    dy_f = (y - y_arm) * finger_blend

    lean_x = float(rng.uniform(-0.32, 0.38) if is_train else 0.15)
    lean_y = float(rng.uniform(0.35, 0.72) if is_train else 0.50)
    lean_z = math.sqrt(max(0.15, 1.0 - lean_x * lean_x - lean_y * lean_y))

    sx_v = lean_x - dx_f / L_grip
    sy_v = lean_y - dy_f / L_grip
    sz_v = np.full(M, lean_z, dtype=np.float32)
    sn = np.sqrt(sx_v * sx_v + sy_v * sy_v + sz_v * sz_v)
    ux, uy, uz = sx_v / sn, sy_v / sn, sz_v / sn

    top_x = x + L_pen * ux
    top_y = y + L_pen * uy
    top_z = z + L_pen * uz

    elev_deg = float(rng.uniform(22.0, 68.0) if is_train else 45.0)
    theta = math.radians(elev_deg)
    sin_th, cos_th = math.sin(theta), math.cos(theta)
    roll_rad = math.radians(float(rng.uniform(-9.0, 9.0) if is_train else 0.0))
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)

    cam_tx = top_x
    cam_ty = top_y * sin_th - top_z * cos_th
    cam_dx = -ux
    cam_dy = -uy * sin_th + uz * cos_th

    # Correlated HD barrel-edge RANSAC shaft-angle noise
    ang_deg = float(rng.uniform(0.25, 1.35) if is_train else (0.55 if mode != "val_clean" else 0.35))
    ang_noise = _smooth_1d(rng.normal(0.0, math.radians(ang_deg), size=M).astype(np.float32), 2.5)
    cn, sn_a = np.cos(ang_noise), np.sin(ang_noise)
    meas_dx = cam_dx * cn - cam_dy * sn_a
    meas_dy = cam_dx * sn_a + cam_dy * cn

    # Unit 2D image-plane shaft direction (what HD barrel RANSAC actually reports!)
    sh_mag = np.maximum(1e-5, np.hypot(meas_dx, meas_dy))
    unit_sh_x = meas_dx / sh_mag
    unit_sh_y = meas_dy / sh_mag

    # Lever calibration distribution covering FULL [0.0x, 1.55x] range during training!
    if fixed_lever_mult is not None:
        L_mult = fixed_lever_mult
    elif is_train:
        r_l = rng.random()
        if r_l < 0.32:
            # Severe under-estimation & raw pen-top (0.0x - 0.65x): eliminates the lever cliff!
            L_mult = float(rng.uniform(0.0, 0.65))
        elif r_l < 0.80:
            L_mult = float(rng.uniform(0.65, 1.25))
        else:
            L_mult = float(rng.uniform(1.25, 1.55))
    elif mode == "val_low_lever":
        L_mult = 0.40
    else:
        L_mult = 1.0

    L_est = L_pen * L_mult
    y_gain_est = (1.0 / max(0.22, sin_th)) * (float(rng.uniform(0.78, 1.22)) if is_train else 1.0)

    rec_x = cam_tx + L_est * meas_dx
    rec_y = (cam_ty + L_est * meas_dy) * y_gain_est

    out_x = cr * rec_x - sr * rec_y
    out_y = sr * rec_x + cr * rec_y

    fps = float(rng.uniform(24.0, 55.0) if is_train else 30.0)
    dt_cam = 1.0 / fps
    t_end = float(t_sec[-1])
    n_frames = max(8, int(t_end / dt_cam))
    t_cam = np.linspace(0.0, t_end, n_frames, dtype=np.float32)
    if is_train and n_frames > 4:
        jitter = rng.uniform(-0.18 * dt_cam, 0.18 * dt_cam, size=n_frames).astype(np.float32)
        jitter[0] = 0.0
        jitter[-1] = 0.0
        t_cam = np.sort(np.clip(t_cam + jitter, 0.0, t_end))

    x_cam = np.interp(t_cam, t_sec, out_x).astype(np.float32)
    y_cam = np.interp(t_cam, t_sec, out_y).astype(np.float32)
    shx_cam = np.interp(t_cam, t_sec, unit_sh_x).astype(np.float32)
    shy_cam = np.interp(t_cam, t_sec, unit_sh_y).astype(np.float32)
    down_cam = (np.interp(t_cam, t_sec, pen_down) >= 0.5).astype(np.float32)

    if is_train:
        if rng.random() < 0.88:
            px_n = letter_h_mm * float(rng.uniform(0.008, 0.042))
            x_cam += rng.normal(0.0, px_n, size=n_frames).astype(np.float32)
            y_cam += rng.normal(0.0, px_n, size=n_frames).astype(np.float32)
        if n_frames > 20 and rng.random() < 0.35:
            for _ in range(int(rng.integers(1, 3))):
                idx = int(rng.integers(3, n_frames - 5))
                span = int(rng.integers(1, 4))
                xa, xb = x_cam[idx - 1], x_cam[min(n_frames - 1, idx + span)]
                ya, yb = y_cam[idx - 1], y_cam[min(n_frames - 1, idx + span)]
                for j in range(span):
                    w = (j + 1) / (span + 1)
                    x_cam[idx + j] = (1.0 - w) * xa + w * xb
                    y_cam[idx + j] = (1.0 - w) * ya + w * yb
        if rng.random() < 0.80 and n_frames >= 5:
            sig = float(rng.uniform(0.40, 0.85))
            x_cam = _smooth_1d(x_cam, sig)
            y_cam = _smooth_1d(y_cam, sig)
            shx_cam = _smooth_1d(shx_cam, sig)
            shy_cam = _smooth_1d(shy_cam, sig)

    # 12% shaft-channel dropout during training so model remains strong even when barrel RANSAC drops!
    shaft_u = np.stack([shx_cam, shy_cam], axis=1)
    if is_train and rng.random() < 0.12:
        shaft_u = None

    return np.stack([x_cam, y_cam], axis=1), t_cam, shaft_u, down_cam


def sample_to_v3_features(
    drawing_xy_eos: np.ndarray,
    rng: np.random.Generator,
    mode: str = "train",
    step_ratio: float = 0.19,
    max_steps: int = 288,
    fixed_lever_mult: float | None = None,
    fixed_finger_blend: float | None = None,
):
    nib = strokes_to_3d_nib_trajectory(drawing_xy_eos, rng, augment=(mode == "train"))
    if nib is None:
        return None, None
    xyz, t_sec, pen_down, letter_h_mm = nib
    xy_rec, t_cam, shaft_u, down_cam = simulate_3d_pentop_v3(
        xyz, t_sec, pen_down, letter_h_mm, rng,
        mode=mode, fixed_lever_mult=fixed_lever_mult, fixed_finger_blend=fixed_finger_blend
    )
    feats, rdown = extract_11ch_features(xy_rec, t_cam, shaft_u, down_cam, step_ratio=step_ratio, max_steps=max_steps)
    if feats is None:
        return None, None
    if mode == "train":
        feats = apply_spec_augment(feats, rng)
    return feats, rdown
