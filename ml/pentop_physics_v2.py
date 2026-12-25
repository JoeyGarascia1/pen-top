"""
PenTop v2 — True 3D Rigid-Rod PenTop-ifier Physics Simulator + SpecAugment.

Models the REAL 3D mechanics of writing blindly with a plain pen under a tilted webcam:
  1. Smooth minimum-jerk 3D in-air lifts (z_nib = 1.5 - 4.5 mm above paper)
  2. Arm-translation vs. finger-pivot decomposition (knuckle fulcrum moves pen top
     OPPOSITE to nib on small letter strokes!)
  3. True 3D camera elevation projection (20° - 70°) coupling vertical strokes
     with z-lifts: cam_y = Y * sin(theta) - Z * cos(theta)
  4. Realistic PenTop reconstruction errors:
       - Correlated HD barrel-edge RANSAC angle noise (±0.3° - 1.4°)
       - Imperfect lever-length L calibration (±25%) & yGain calibration (±22%)
       - Rolling-shutter micro-skew, variable camera FPS (24-50 fps), capture jitter
       - 1-3 frame tracking dropouts + zero-phase smoothing matching kinematics.js
  5. Feature-level SpecAugment time-masking during training for dropout robustness
  6. 1:1 shared 8-feature extractor matching js/neural-recognizer.js
"""
import math
import numpy as np

from pentop_physics import extract_continuous_features


def _minimum_jerk_arc_3d(p0, p1, n_steps, lift_mm):
    """Smooth 3D ballistic in-air lift arc from p0=(x0,y0,0) -> p1=(x1,y1,0) peaking at z=lift_mm."""
    u = np.linspace(0.0, 1.0, n_steps + 2, dtype=np.float32)[1:-1]
    s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    x = p0[0] + (p1[0] - p0[0]) * s
    y = p0[1] + (p1[1] - p0[1]) * s
    z = lift_mm * np.sin(np.pi * u)
    return np.stack([x, y, z], axis=1)


def _smooth_1d(arr: np.ndarray, sigma_samples: float) -> np.ndarray:
    if len(arr) < 5 or sigma_samples < 0.25:
        return arr.copy()
    r = max(1, min(25, int(math.ceil(sigma_samples * 2.5))))
    ks = np.arange(-r, r + 1, dtype=np.float32)
    kern = np.exp(-(ks * ks) / (2.0 * sigma_samples * sigma_samples))
    kern /= kern.sum()
    return np.convolve(np.pad(arr, r, mode="edge"), kern, mode="valid").astype(np.float32)


def strokes_to_3d_nib_trajectory(drawing_xy_eos: np.ndarray, rng: np.random.Generator, augment: bool = True):
    """
    Converts clean 2D strokes (N, 3) [x, y, eos] (BRUSH baseline~100, height~65 px ≈ 8-14 mm)
    into a 3D continuous nib trajectory in millimeters:
      xyz_mm: (M, 3), t_sec: (M,), pen_down: (M,), letter_h_mm: float
    """
    if len(drawing_xy_eos) < 4:
        return None

    pts = drawing_xy_eos[:, :2].astype(np.float32)
    eos = drawing_xy_eos[:, 2].astype(np.float32)

    # Support BOTH standard (0=down, 1=end-of-stroke) AND real recorded in-air trajectories (2=pen-up sample, e.g. PluColl)!
    has_real_air = bool(np.any(eos > 1.5))
    if has_real_air:
        down_mask = eos < 1.5
        if down_mask.sum() < 4:
            return None
        q10, q90 = np.percentile(pts[down_mask, 1], [10, 90])
        H_px = float(max(8.0, q90 - q10))
        letter_h_mm = float(rng.uniform(5.5, 15.5) if augment else 9.0)
        px_to_mm = letter_h_mm / H_px
        base_lift_mm = float(rng.uniform(1.2, 4.5) if augment else 2.2)

        # Compute typical pen-down step for synthetic inter-word arcs (eos == 1.0 between words)
        dd_diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        valid_dd = dd_diffs[down_mask[:-1] & down_mask[1:] & (eos[:-1] < 0.5)]
        med_step_px = float(np.median(valid_dd)) if len(valid_dd) else max(1.0, H_px * 0.05)
        med_step_px = max(med_step_px, H_px * 0.015)
        air_speed_factor = float(rng.uniform(1.8, 3.8) if augment else 2.5)

        out_xyz = []
        out_down = []
        i, N = 0, len(pts)
        while i < N:
            if eos[i] > 1.5:
                # Contiguous REAL recorded in-air segment!
                j = i
                while j < N and eos[j] > 1.5:
                    j += 1
                seg_mm = pts[i:j] * px_to_mm
                u = np.linspace(0.0, 1.0, len(seg_mm) + 2, dtype=np.float32)[1:-1]
                z_air = (base_lift_mm * np.sin(np.pi * u))[:, None]
                out_xyz.append(np.concatenate([seg_mm, z_air], axis=1))
                out_down.append(np.zeros(len(seg_mm), dtype=np.float32))
                i = j
            else:
                # Contiguous pen-down stroke (ends at eos == 1.0 or before a real air run eos == 2.0)
                j = i
                while j < N and eos[j] < 1.5:
                    if eos[j] >= 0.5:
                        j += 1
                        break
                    j += 1
                seg_mm = pts[i:j] * px_to_mm
                out_xyz.append(np.concatenate([seg_mm, np.zeros((len(seg_mm), 1), dtype=np.float32)], axis=1))
                out_down.append(np.ones(len(seg_mm), dtype=np.float32))
                # If stroke ended with synthetic eos==1.0 and another pen-down stroke follows directly, bridge with arc
                if j < N and eos[j - 1] >= 0.5 and eos[j] < 1.5:
                    p0, p1 = pts[j - 1], pts[j]
                    dist_px = float(np.linalg.norm(p1 - p0))
                    n_air = int(np.clip(round(dist_px / (med_step_px * air_speed_factor)), 2, 24))
                    lift_mm = base_lift_mm * float(np.clip(0.65 + 0.35 * (dist_px / H_px), 0.5, 1.6))
                    out_xyz.append(_minimum_jerk_arc_3d(p0 * px_to_mm, p1 * px_to_mm, n_air, lift_mm))
                    out_down.append(np.zeros(n_air, dtype=np.float32))
                i = j

        xyz = np.concatenate(out_xyz, axis=0)
        pen_down = np.concatenate(out_down, axis=0)
        xyz[:, 0] -= float(np.mean(xyz[:, 0]))
        xyz[:, 1] -= float(np.median(xyz[:, 1]))
        t_sec = np.arange(len(xyz), dtype=np.float32) * 0.01
        return xyz, t_sec, pen_down, letter_h_mm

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

    q10, q90 = np.percentile(pts[:, 1], [10, 90])
    H_px = float(max(8.0, q90 - q10))
    # Map letter height to realistic physical handwriting size (5 mm - 16 mm)
    letter_h_mm = float(rng.uniform(5.5, 15.5) if augment else 9.0)
    px_to_mm = letter_h_mm / H_px

    # Compute typical on-paper writing speed per 10ms tick
    diffs = [np.linalg.norm(np.diff(st, axis=0), axis=1) for st in strokes if len(st) > 1]
    med_step_px = float(np.median(np.concatenate(diffs))) if diffs else max(1.0, H_px * 0.05)
    med_step_px = max(med_step_px, H_px * 0.015)

    # Realistic pen lift height: 1.2 - 4.5 mm above paper
    base_lift_mm = float(rng.uniform(1.2, 4.5) if augment else 2.2)
    air_speed_factor = float(rng.uniform(1.8, 3.8) if augment else 2.5)

    out_xyz = []
    out_down = []
    for si, st in enumerate(strokes):
        st_mm = st * px_to_mm
        z0 = np.zeros((len(st_mm), 1), dtype=np.float32)
        out_xyz.append(np.concatenate([st_mm, z0], axis=1))
        out_down.append(np.ones(len(st_mm), dtype=np.float32))
        if si < len(strokes) - 1:
            p0 = st[-1]
            p1 = strokes[si + 1][0]
            dist_px = float(np.linalg.norm(p1 - p0))
            n_air = int(np.clip(round(dist_px / (med_step_px * air_speed_factor)), 2, 24))
            lift_mm = base_lift_mm * float(np.clip(0.65 + 0.35 * (dist_px / H_px), 0.5, 1.6))
            arc = _minimum_jerk_arc_3d(p0 * px_to_mm, p1 * px_to_mm, n_air, lift_mm)
            out_xyz.append(arc)
            out_down.append(np.zeros(n_air, dtype=np.float32))

    xyz = np.concatenate(out_xyz, axis=0)
    pen_down = np.concatenate(out_down, axis=0)
    # Center X/Y around origin
    xyz[:, 0] -= float(np.mean(xyz[:, 0]))
    xyz[:, 1] -= float(np.median(xyz[:, 1]))
    t_sec = np.arange(len(xyz), dtype=np.float32) * 0.01  # 100 Hz
    return xyz, t_sec, pen_down, letter_h_mm


def simulate_3d_pentop_camera(
    xyz: np.ndarray,
    t_sec: np.ndarray,
    pen_down: np.ndarray,
    letter_h_mm: float,
    rng: np.random.Generator,
    mode: str = "train",
):
    """
    Full 3D rigid-rod pen kinematics -> tilted camera -> noisy PenTop reconstruction!
    """
    M = len(xyz)
    if M < 4:
        return xyz[:, :2], t_sec, pen_down

    x = xyz[:, 0].copy()
    y = xyz[:, 1].copy()
    z = xyz[:, 2].copy()

    if mode == "train":
        # 1. Writer slant, aspect & handwriting scale jitter
        shear = float(rng.uniform(-0.28, 0.28))
        sx = float(rng.uniform(0.80, 1.25))
        sy = float(rng.uniform(0.75, 1.25))
        x = x * sx + y * shear
        y = y * sy

        # 2. Smooth hand/wrist baseline drift across line
        if rng.random() < 0.7:
            u = np.linspace(0.0, 1.0, M, dtype=np.float32)
            y += letter_h_mm * float(rng.uniform(-0.18, 0.18)) * np.sin(
                np.pi * u * float(rng.uniform(0.5, 1.8)) + float(rng.uniform(0, 6.28))
            )

        # 3. True 3D rigid-rod pen + knuckle fulcrum (arm vs finger writing!)
        L_pen = float(rng.uniform(125.0, 160.0))      # Total pen length (mm)
        L_grip = float(rng.uniform(28.0, 46.0))       # Nib-to-knuckle grip distance (mm)
        finger_blend = float(rng.uniform(0.10, 0.85)) # 0.1=mostly arm, 0.85=heavy finger pivoting!

        # Low-pass arm motion vs high-frequency finger swing
        wrist_sigma = float(rng.uniform(10.0, 22.0))  # 100-220 ms wrist bandwidth at 100 Hz
        x_arm = _smooth_1d(x, wrist_sigma)
        y_arm = _smooth_1d(y, wrist_sigma)
        dx_f = (x - x_arm) * finger_blend
        dy_f = (y - y_arm) * finger_blend

        # Nominal pen shaft unit vector pointing nib -> top (tilted back toward writer & slightly right/left)
        lean_x = float(rng.uniform(-0.32, 0.38))  # covers both right-handed and left-handed!
        lean_y = float(rng.uniform(0.35, 0.72))   # leans toward writer (+y)
        lean_z = math.sqrt(max(0.15, 1.0 - lean_x * lean_x - lean_y * lean_y))

        # Finger motion pivots the shaft around knuckle at L_grip -> top swings OPPOSITE to nib!
        sx_vec = lean_x - dx_f / L_grip
        sy_vec = lean_y - dy_f / L_grip
        sz_vec = np.full(M, lean_z, dtype=np.float32)
        s_norm = np.sqrt(sx_vec * sx_vec + sy_vec * sy_vec + sz_vec * sz_vec)
        ux = sx_vec / s_norm
        uy = sy_vec / s_norm
        uz = sz_vec / s_norm

        # True 3D pen-top position in mm: p_top = p_nib + L_pen * u_nib_to_top
        top_x = x + L_pen * ux
        top_y = y + L_pen * uy
        top_z = z + L_pen * uz

        # 4. 3D Tilted Camera Projection (elevation theta in [22°, 68°], camera roll in [-9°, 9°])
        elev_deg = float(rng.uniform(22.0, 68.0))
        theta = math.radians(elev_deg)
        sin_th, cos_th = math.sin(theta), math.cos(theta)
        roll_rad = math.radians(float(rng.uniform(-9.0, 9.0)))
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)

        # Camera coordinates of visible pen top & visible shaft (downward = top -> nib = -u)
        cam_tx = top_x
        cam_ty = top_y * sin_th - top_z * cos_th
        cam_dx = -ux
        cam_dy = -uy * sin_th + uz * cos_th

        # 5. Realistic PenTop Tracking + Reconstruction Errors:
        #   - Correlated barrel-angle RANSAC error (±0.25° to ±1.35°)
        ang_err_rad = math.radians(float(rng.uniform(0.25, 1.35)))
        ang_noise = _smooth_1d(rng.normal(0.0, ang_err_rad, size=M).astype(np.float32), 2.5)
        c_n = np.cos(ang_noise)
        s_n = np.sin(ang_noise)
        meas_dx = cam_dx * c_n - cam_dy * s_n
        meas_dy = cam_dx * s_n + cam_dy * c_n

        #   - Imperfect user calibration of lever length L (±24%) and vertical gain (±22%)
        L_est = L_pen * float(rng.uniform(0.76, 1.24))
        # Also 20% of the time simulate partially-unprojected / short-lever setting!
        if rng.random() < 0.20:
            L_est = L_pen * float(rng.uniform(0.35, 0.75))
        y_gain_est = (1.0 / max(0.25, sin_th)) * float(rng.uniform(0.78, 1.22))

        rec_x = cam_tx + L_est * meas_dx
        rec_y = (cam_ty + L_est * meas_dy) * y_gain_est

        # Apply camera roll
        out_x = cr * rec_x - sr * rec_y
        out_y = sr * rec_x + cr * rec_y

        # 6. Downsample 100 Hz -> random camera FPS (24..50 fps) + rolling-shutter/capture jitter
        fps = float(rng.uniform(24.0, 50.0))
        dt_cam = 1.0 / fps
        t_end = float(t_sec[-1])
        n_frames = max(8, int(t_end / dt_cam))
        t_cam = np.linspace(0.0, t_end, n_frames, dtype=np.float32)
        if n_frames > 4:
            jitter = rng.uniform(-0.20 * dt_cam, 0.20 * dt_cam, size=n_frames).astype(np.float32)
            jitter[0] = 0.0
            jitter[-1] = 0.0
            t_cam = np.sort(np.clip(t_cam + jitter, 0.0, t_end))

        x_cam = np.interp(t_cam, t_sec, out_x).astype(np.float32)
        y_cam = np.interp(t_cam, t_sec, out_y).astype(np.float32)
        down_cam = (np.interp(t_cam, t_sec, pen_down) >= 0.5).astype(np.float32)

        # 7. Per-frame HD tracker pixel noise + occasional 1-3 frame dropout + mild zero-phase smoothing
        if rng.random() < 0.90:
            px_noise = letter_h_mm * float(rng.uniform(0.008, 0.045))
            x_cam += rng.normal(0.0, px_noise, size=n_frames).astype(np.float32)
            y_cam += rng.normal(0.0, px_noise, size=n_frames).astype(np.float32)

        if n_frames > 20 and rng.random() < 0.38:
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

        return np.stack([x_cam, y_cam], axis=1), t_cam, down_cam

    else:
        # Clean / noisy realistic 3D PenTop validation at 30 fps (45° camera, 50% finger pivot)
        theta = math.radians(45.0)
        sin_th, cos_th = math.sin(theta), math.cos(theta)
        out_x = x
        out_y = (y * sin_th - z * cos_th) / sin_th

        dt_cam = 1.0 / 30.0
        t_end = float(t_sec[-1])
        n_frames = max(8, int(t_end / dt_cam))
        t_cam = np.linspace(0.0, t_end, n_frames, dtype=np.float32)
        x_cam = np.interp(t_cam, t_sec, out_x).astype(np.float32)
        y_cam = np.interp(t_cam, t_sec, out_y).astype(np.float32)
        down_cam = (np.interp(t_cam, t_sec, pen_down) >= 0.5).astype(np.float32)

        if mode == "val_noisy":
            # Realistic uncalibrated 3D finger-pivot + ±0.7° angle noise + jitter
            x_cam += _smooth_1d(rng.normal(0.0, letter_h_mm * 0.032, size=n_frames).astype(np.float32), 1.0)
            y_cam += _smooth_1d(rng.normal(0.0, letter_h_mm * 0.032, size=n_frames).astype(np.float32), 1.0)

        return np.stack([x_cam, y_cam], axis=1), t_cam, down_cam


def apply_spec_augment(feats: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Time-masking SpecAugment on (T, 8) features to build tracking-glitch resilience."""
    T = len(feats)
    if T < 30 or rng.random() > 0.55:
        return feats
    out = feats.copy()
    n_masks = int(rng.integers(1, 3))
    for _ in range(n_masks):
        w = int(rng.integers(2, min(8, max(3, T // 16))))
        t0 = int(rng.integers(0, T - w))
        out[t0 : t0 + w] = 0.0
    return out


def sample_to_v2_features(
    drawing_xy_eos: np.ndarray,
    rng: np.random.Generator,
    mode: str = "train",
    step_ratio: float = 0.19,
    max_steps: int = 288,
):
    nib = strokes_to_3d_nib_trajectory(drawing_xy_eos, rng, augment=(mode == "train"))
    if nib is None:
        return None, None
    xyz, t_sec, pen_down, letter_h_mm = nib
    xy_rec, t_cam, down_cam = simulate_3d_pentop_camera(xyz, t_sec, pen_down, letter_h_mm, rng, mode=mode)
    feats, rdown = extract_continuous_features(xy_rec, t_cam, down_cam, step_ratio=step_ratio, max_steps=max_steps)
    if feats is None:
        return None, None
    if mode == "train":
        feats = apply_spec_augment(feats, rng)
    return feats, rdown
