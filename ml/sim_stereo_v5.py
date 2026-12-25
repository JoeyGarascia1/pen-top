"""PenTop v5-Stereo: True Vectorized 2-Camera Forward-Projected Stereo 3D Simulator (18-ch, MAX_STEPS=640).

Fixes every sim-to-real gap identified in the v4-Stereo audit:
  1. True Step-2 pen-length calibration error: N_hat = T_hat + (1 + eps_L)*L*d_hat (authentically scales
     finger-pivot strokes vs arm strokes & injects tilt-coupled Z-ripple instead of H-cancelled uniform scale).
  2. True 2-camera pinhole forward projection (38°-88° azimuth, 18°-42° elevation) + cap-ray midpoint +
     barrel-plane intersection (n1 x n2), yielding authentic anisotropic XY/Z noise, d_page, and d_miss!
  3. Residual rolling-shutter per-row lag + intra-frame barrel tilt shear (MacBook 30fps vs iPhone 60fps).
  4. Bursty hand-shortened barrel-angle noise spans (3x variance when fingers creep up barrel) + slow du2 slip.
  5. Authentic plane-projected 1-camera occlusion fallback (shifts lifted nib along barrel lean onto z=0).
  6. 18-ch metric + 3D barrel + stereo quality features (max_steps=640) matching js/features-stereo.js.
"""
import math
import numpy as np

from pentop_physics_v2 import strokes_to_3d_nib_trajectory, _smooth_1d, apply_spec_augment
from features_stereo import F_STEREO_V5, MAX_STEPS_STEREO_V5, STEP_RATIO_STEREO, extract_stereo_18ch

IN_FEATURES = F_STEREO_V5
MAX_STEPS = MAX_STEPS_STEREO_V5

EVAL_VIEWS = [
    ("stereo-std", dict(wild=False), True),
    ("stereo-wild", dict(wild=True), True),
]


def _smooth_zero_phase(arr: np.ndarray, sigma: float = 0.55) -> np.ndarray:
    if len(arr) < 5 or sigma < 0.25:
        return arr.copy()
    return _smooth_1d(arr.astype(np.float32), sigma).astype(np.float64)


def _look_at_cam(pos: np.ndarray, target: np.ndarray, f_px: float, w: float = 1280.0, h: float = 720.0):
    """Build world->cam rotation R (rows = cam right, cam down, cam forward) looking from pos -> target."""
    z_axis = target - pos
    z_axis /= max(1e-9, float(np.linalg.norm(z_axis)))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(z_axis, world_up)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis /= float(np.linalg.norm(x_axis))
    y_axis = np.cross(z_axis, x_axis)  # +Y points DOWN in image!
    R = np.stack([x_axis, y_axis, z_axis], axis=0)  # (3, 3)
    return dict(O=pos, R=R, f=f_px, cx=w * 0.5, cy=h * 0.5, w=w, h=h)


def _project_pts(cam, P: np.ndarray):
    """Project (N, 3) world points into pixel coords (N, 2) + cam depth (N,)."""
    Pc = (P - cam["O"]) @ cam["R"].T
    zc = np.maximum(20.0, Pc[:, 2])
    u = cam["cx"] + cam["f"] * (Pc[:, 0] / zc)
    v = cam["cy"] + cam["f"] * (Pc[:, 1] / zc)
    return np.stack([u, v], axis=1), zc


def _pixel_rays_world(cam, xy: np.ndarray):
    """Unproject (N, 2) pixel coords to unit world rays (N, 3)."""
    dx = (xy[:, 0] - cam["cx"]) / cam["f"]
    dy = (xy[:, 1] - cam["cy"]) / cam["f"]
    rc = np.stack([dx, dy, np.ones_like(dx)], axis=1)
    rc /= np.maximum(1e-9, np.linalg.norm(rc, axis=1, keepdims=True))
    return rc @ cam["R"]


def simulate_stereo_v5(draw, rng: np.random.Generator, wild: bool = True):
    """Forward-project 3D rigid-rod handwriting through 2 pinhole cameras and reconstruct metric stereo nib."""
    nib = strokes_to_3d_nib_trajectory(np.asarray(draw, np.float32), rng, augment=wild)
    if nib is None:
        return None
    xyz, t_100hz, down_100hz, h0 = nib

    U = (lambda a, b: 0.5 * (a + b)) if not wild else (lambda a, b: float(rng.uniform(a, b)))

    # 1. Realistic handwriting scale (4.5 - 15 mm), slant, aspect, and subtle baseline curve
    h = 8.0 if not wild else float(np.clip(8.0 * math.exp(rng.normal(0.0, 0.30)), 4.2, 15.0))
    scale = h / max(1e-3, h0)
    x = xyz[:, 0].astype(np.float64) * scale
    y = xyz[:, 1].astype(np.float64) * scale
    z = xyz[:, 2].astype(np.float64) * (1.0 if not wild else U(0.80, 1.35))

    if wild:
        x = x * U(0.84, 1.20) + y * U(-0.24, 0.24)
        y = y * U(0.80, 1.20)
        if rng.random() < 0.65:
            u = np.linspace(0.0, 1.0, len(x))
            y = y + h * U(-0.15, 0.15) * np.sin(np.pi * u * U(0.5, 1.8) + U(0.0, 6.28))

    # 2. Resample onto realistic 60 fps (or 30-60 fps in wild) writing timeline
    speed_mult = 1.0 if not wild else U(0.70, 1.55)
    t_total = float(t_100hz[-1]) * speed_mult
    fps = 60.0 if not wild else (60.0 if rng.random() < 0.78 else U(30.0, 58.0))
    n = max(14, int(round(t_total * fps)))
    tc = np.linspace(0.0, t_total, n)
    if wild:
        tc = np.sort(np.clip(tc + rng.uniform(-0.04, 0.04, n) / fps, 0.0, t_total))
    t_scaled = t_100hz.astype(np.float64) * speed_mult
    x60 = np.interp(tc, t_scaled, x)
    y60 = np.interp(tc, t_scaled, y)
    z60 = np.interp(tc, t_scaled, z)
    down60 = (np.interp(tc, t_scaled, down_100hz.astype(np.float64)) >= 0.5).astype(np.float32)

    # 3. Synthesize realistic 3D rigid-rod barrel direction d_true (cap -> nib, dz < 0)
    # Mix planted-wrist (50%), hybrid (25%), sliding-wrist (25%)
    L_true = 140.0 if not wild else U(128.0, 155.0)
    hand_r = rng.random() if wild else 0.3
    if hand_r < 0.50:
        wrist_sig = U(18.0, 42.0)  # planted wrist: knuckle pivot drives barrel lean strongly
        rho_x = U(0.24, 0.55)
        rho_y = U(0.24, 0.55)
    elif hand_r < 0.75:
        wrist_sig = U(8.0, 18.0)   # hybrid wrist
        rho_x = U(0.32, 0.65)
        rho_y = U(0.32, 0.65)
    else:
        wrist_sig = U(2.0, 6.0)    # sliding wrist: small barrel oscillation
        rho_x = U(0.55, 0.90)
        rho_y = U(0.55, 0.90)

    xa = _smooth_zero_phase(x60, wrist_sig)
    ya = _smooth_zero_phase(y60, wrist_sig)

    # Handedness: 88% right-handed (cap leans toward +x/+y), 12% left-handed
    left_hand = wild and (rng.random() < 0.12)
    lx = (U(-0.34, -0.06) if left_hand else U(0.06, 0.34)) if wild else 0.16
    ly = U(0.30, 0.62) if wild else 0.46
    lz = math.sqrt(max(0.25, 1.0 - lx * lx - ly * ly))

    # Upward unit vector v_up (nib -> cap) pivots opposite nib relative to knuckle anchor!
    vux = lx - (x60 - xa) / (rho_x * L_true)
    vuy = ly - (y60 - ya) / (rho_y * L_true)
    vuz = np.full(n, lz, dtype=np.float64)
    vun = np.maximum(1e-6, np.sqrt(vux * vux + vuy * vuy + vuz * vuz))
    # Barrel direction d_true points DOWN from cap -> nib: T = N - L * d_true
    d_true = np.stack([-vux / vun, -vuy / vun, -vuz / vun], axis=1)
    N_true = np.stack([x60, y60, z60], axis=1)
    T_true = N_true - L_true * d_true
    Q_true = T_true + 55.0 * d_true  # second geometric point along barrel

    # 4. Place 2 pinhole cameras (Cam 1 MacBook front, Cam 2 iPhone side 38°-88°)
    az1 = math.radians(0.0 if not wild else U(-12.0, 12.0))
    el1 = math.radians(32.0 if not wild else U(22.0, 44.0))
    dist1 = 420.0 if not wild else U(340.0, 520.0)
    sep_deg = 65.0 if not wild else U(38.0, 88.0)
    side_sign = -1.0 if (not wild or not left_hand) else 1.0
    if wild and rng.random() < 0.18:
        side_sign = -side_sign
    az2 = az1 + side_sign * math.radians(sep_deg)
    el2 = math.radians(26.0 if not wild else U(18.0, 38.0))
    dist2 = 380.0 if not wild else U(300.0, 480.0)

    target = np.array([0.0, 0.0, 75.0], dtype=np.float64)  # aim around pen cap zone
    cam_pos = lambda az, el, dist: np.array([
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el),
    ], dtype=np.float64)
    cam1 = _look_at_cam(cam_pos(az1, el1, dist1), target, f_px=1280.0 * (0.785 if not wild else U(0.75, 0.82)))
    cam2 = _look_at_cam(cam_pos(az2, el2, dist2), target, f_px=1280.0 * (0.701 if not wild else U(0.66, 0.74)))

    # 5. Forward project cap T and barrel point Q into both cameras
    p1_t, _ = _project_pts(cam1, T_true)
    p1_q, _ = _project_pts(cam1, Q_true)
    p2_t, _ = _project_pts(cam2, T_true)
    p2_q, _ = _project_pts(cam2, Q_true)

    u1 = p1_q - p1_t
    u1 /= np.maximum(1e-6, np.linalg.norm(u1, axis=1, keepdims=True))
    u2 = p2_q - p2_t
    u2 /= np.maximum(1e-6, np.linalg.norm(u2, axis=1, keepdims=True))

    # 6. Inject realistic physical errors:
    # (a) Residual rolling-shutter row lag + intra-frame barrel tilt shear (post-deskew residual ~15-35%, or 100% rarely)
    tc_mono = np.cumsum(np.r_[0.0, np.maximum(1e-4, np.diff(tc))])
    v1x = np.gradient(p1_t[:, 0], tc_mono)
    v1y = np.gradient(p1_t[:, 1], tc_mono)
    v2x = np.gradient(p2_t[:, 0], tc_mono)
    v2y = np.gradient(p2_t[:, 1], tc_mono)

    rs_frac = 0.20 if not wild else (U(0.10, 0.40) if rng.random() < 0.85 else U(0.45, 1.0))
    t_read1 = 0.018 * rs_frac
    t_read2 = 0.008 * rs_frac
    dt_sync = 0.0 if not wild else float(rng.normal(0.0, 0.0014))  # ±1.4 ms residual sync jitter

    dt1_row = t_read1 * (p1_t[:, 1] / 720.0 - 0.5) + dt_sync
    dt2_row = t_read2 * (p2_t[:, 1] / 720.0 - 0.5)
    p1_m = p1_t + np.stack([v1x * dt1_row, v1y * dt1_row], axis=1)
    p2_m = p2_t + np.stack([v2x * dt2_row, v2y * dt2_row], axis=1)

    # Intra-frame barrel shear: u_obs = norm(u + (t_read / H) * u_y * v_cap)
    a1 = t_read1 / 720.0
    a2 = t_read2 / 720.0
    u1_m = np.stack([u1[:, 0] + a1 * u1[:, 1] * v1x, u1[:, 1] + a1 * u1[:, 1] * v1y], axis=1)
    u2_m = np.stack([u2[:, 0] + a2 * u2[:, 1] * v2x, u2[:, 1] + a2 * u2[:, 1] * v2y], axis=1)
    u1_m /= np.maximum(1e-6, np.linalg.norm(u1_m, axis=1, keepdims=True))
    u2_m /= np.maximum(1e-6, np.linalg.norm(u2_m, axis=1, keepdims=True))

    # (b) Sub-pixel cap noise + barrel angle noise + bursty hand-occlusion shortening + slow du2 slip
    px_std1 = 0.45 if not wild else U(0.28, 0.90)
    px_std2 = 0.35 if not wild else U(0.22, 0.72)  # iPhone 60fps / 1080p sharper
    ang_std1 = math.radians(0.22 if not wild else U(0.14, 0.44))
    ang_std2 = math.radians(0.18 if not wild else U(0.12, 0.36))

    p1_m = p1_m + rng.normal(0.0, px_std1, p1_m.shape)
    p2_m = p2_m + rng.normal(0.0, px_std2, p2_m.shape)

    # Slow longitudinal click-height aperture slip along Cam 2 barrel (du2 drift)
    if wild:
        du2_slip = _smooth_1d(rng.normal(0.0, 1.0, n).astype(np.float32), 14.0).astype(np.float64) * U(0.0, 5.0)
        p2_m = p2_m + u2_m * du2_slip[:, None]

    # Angular noise + bursty hand-shortened barrel spans (3x angle variance)
    ang_n1 = rng.normal(0.0, ang_std1, n)
    ang_n2 = rng.normal(0.0, ang_std2, n)
    if wild and n > 28 and rng.random() < 0.45:
        s0 = int(rng.integers(2, n - 10))
        sp = int(rng.integers(5, min(20, n - s0)))
        ang_n1[s0 : s0 + sp] *= U(2.2, 3.8)
    if wild and n > 28 and rng.random() < 0.35:
        s0 = int(rng.integers(2, n - 10))
        sp = int(rng.integers(5, min(18, n - s0)))
        ang_n2[s0 : s0 + sp] *= U(2.0, 3.4)

    def _rot2(u, ang):
        ca, sa = np.cos(ang), np.sin(ang)
        return np.stack([u[:, 0] * ca - u[:, 1] * sa, u[:, 0] * sa + u[:, 1] * ca], axis=1)

    u1_m = _rot2(u1_m, ang_n1)
    u2_m = _rot2(u2_m, ang_n2)

    # 7. Vectorized 2-camera triangulation (cap ray midpoint -> T_hat & miss_mm; barrel plane n1 x n2 -> d_hat)
    v1 = _pixel_rays_world(cam1, p1_m)
    v2 = _pixel_rays_world(cam2, p2_m)
    w0 = cam1["O"] - cam2["O"]  # (3,)
    b = np.sum(v1 * v2, axis=1)
    d_w1 = v1 @ w0
    d_w2 = v2 @ w0
    denom = np.maximum(1e-6, 1.0 - b * b)
    lam1 = (b * d_w2 - d_w1) / denom
    lam2 = (d_w2 - b * d_w1) / denom
    P1 = cam1["O"][None, :] + lam1[:, None] * v1
    P2 = cam2["O"][None, :] + lam2[:, None] * v2
    T_hat = 0.5 * (P1 + P2)
    miss_mm = np.linalg.norm(P1 - P2, axis=1)

    # Barrel-plane intersection (zero aperture error!)
    vq1 = _pixel_rays_world(cam1, p1_m + 40.0 * u1_m)
    vq2 = _pixel_rays_world(cam2, p2_m + 40.0 * u2_m)
    n1 = np.cross(v1, vq1)
    n1 /= np.maximum(1e-9, np.linalg.norm(n1, axis=1, keepdims=True))
    n2 = np.cross(v2, vq2)
    n2 /= np.maximum(1e-9, np.linalg.norm(n2, axis=1, keepdims=True))
    d_hat = np.cross(n1, n2)
    sin_ang = np.linalg.norm(d_hat, axis=1)
    good_d = sin_ang > 0.06
    d_hat = np.where(good_d[:, None], d_hat / np.maximum(1e-6, sin_ang[:, None]), d_true)
    # Disambiguate sign: always points DOWN toward nib (aligned with vq1 - v1)
    flip = np.sum(d_hat * (vq1 - v1), axis=1) < 0
    d_hat = np.where(flip[:, None], -d_hat, d_hat)

    # 8. REAL Step-2 pen-length calibration error (N_hat = T_hat + (1 + eps_L)*L*d_hat) -> authentic finger/arm shift!
    eps_L = 0.0 if not wild else U(-0.075, 0.075)
    L_est = L_true * (1.0 + eps_L)
    N_hat = T_hat + L_est * d_hat
    x_hat = N_hat[:, 0].copy()
    y_hat = N_hat[:, 1].copy()
    z_hat = N_hat[:, 2].copy()

    # Paper-plane calibration residual tilt (±0.45°) and Z-bias (±0.28 mm)
    if wild:
        z_hat = (
            z_hat
            + x_hat * math.tan(math.radians(U(-0.45, 0.45)))
            + y_hat * math.tan(math.radians(U(-0.45, 0.45)))
            + U(-0.28, 0.28)
        )

    # 9. Authentic plane-projected 1-camera occlusion spans (shifts lifted pen along lean onto z=0!)
    z_valid = np.ones(n, dtype=np.float64)
    if wild and n > 28 and rng.random() < 0.55:
        n_occ = int(rng.integers(1, 3))
        for _ in range(n_occ):
            span = int(rng.integers(4, min(20, max(5, n // 5))))
            s0 = int(rng.integers(2, max(3, n - span - 2)))
            sl = slice(s0, s0 + span)
            z_valid[sl] = 0.0
            # Real circle-plane fallback projects lifted nib along barrel lean onto z=0 + mild smooth error
            inv_dz = 1.0 / np.maximum(0.35, -d_true[sl, 2])
            arc = np.sin(np.linspace(0.0, np.pi, span))
            x_hat[sl] = x60[sl] + z60[sl] * d_true[sl, 0] * inv_dz + arc * rng.normal(0.0, 0.50)
            y_hat[sl] = y60[sl] + z60[sl] * d_true[sl, 1] * inv_dz + arc * rng.normal(0.0, 0.50)
            z_hat[sl] = 0.0
            miss_mm[sl] = 6.0

    # Occasional brief both-camera dropout (1-4 frames removed cleanly)
    if wild and n > 30 and rng.random() < 0.25:
        s0 = int(rng.integers(4, n - 8))
        dlen = int(rng.integers(1, 5))
        keep = np.ones(n, dtype=bool)
        keep[s0 : s0 + dlen] = False
        x_hat, y_hat, z_hat = x_hat[keep], y_hat[keep], z_hat[keep]
        d_hat, miss_mm, z_valid, tc, down60 = d_hat[keep], miss_mm[keep], z_valid[keep], tc[keep], down60[keep]

    # 10. RTS-like zero-phase smoothing (sigma=0.55 matches our tightly-coupled IEKF/RTS bandwidth!)
    x_hat = _smooth_zero_phase(x_hat, 0.55)
    y_hat = _smooth_zero_phase(y_hat, 0.55)
    z_sm = _smooth_zero_phase(z_hat, 0.55)
    z_hat = np.where(z_valid > 0.5, z_sm, 0.0)
    d_sm = np.stack([
        _smooth_zero_phase(d_hat[:, 0], 0.65),
        _smooth_zero_phase(d_hat[:, 1], 0.65),
        _smooth_zero_phase(d_hat[:, 2], 0.65),
    ], axis=1)
    d_sm /= np.maximum(1e-6, np.linalg.norm(d_sm, axis=1, keepdims=True))

    # Realistic adaptive zThresh matching StereoCalibrator (floored >= 0.95 mm)
    z_noise_est = float(np.std(z_hat[(z_valid > 0.5) & (down60 > 0.5)])) if np.sum((z_valid > 0.5) & (down60 > 0.5)) > 8 else 0.35
    z_thresh = 1.0 if not wild else float(np.clip(2.6 * z_noise_est + rng.uniform(-0.15, 0.25), 0.90, 2.2))

    return np.stack([x_hat, y_hat], axis=1), z_hat, tc, d_sm, miss_mm, z_valid, z_thresh, down60


def train_sample(draw, rng: np.random.Generator):
    # 85% full wild forward-projected physics + 15% clean stereo-std so clean rigs stay razor-sharp!
    wild = bool(rng.random() < 0.85)
    sim = simulate_stereo_v5(draw, rng, wild=wild)
    if sim is None:
        return None
    xy, z, t_sec, d_page, miss_mm, zv, z_thr, down = sim
    res = extract_stereo_18ch(
        xy, z, t_sec, d_page=d_page, miss_mm=miss_mm, z_valid=zv, z_thresh_mm=z_thr,
        step_ratio=STEP_RATIO_STEREO, max_steps=MAX_STEPS, return_clock=True,
    )
    if res[0] is None:
        return None
    f, cum, g = res
    pen_target = (np.interp(g, cum, down.astype(np.float64)) >= 0.5).astype(np.float32)
    f = apply_spec_augment(f, rng)
    return f, pen_target


def eval_sample(draw, seed: int, wild: bool = False):
    rng = np.random.default_rng(seed)
    sim = simulate_stereo_v5(draw, rng, wild=wild)
    if sim is None:
        return None
    xy, z, t_sec, d_page, miss_mm, zv, z_thr, _ = sim
    return extract_stereo_18ch(
        xy, z, t_sec, d_page=d_page, miss_mm=miss_mm, z_valid=zv, z_thresh_mm=z_thr,
        step_ratio=STEP_RATIO_STEREO, max_steps=MAX_STEPS,
    )
