"""PenTop v6 training physics for two cameras: v5 plus slower writing, tracking gaps, tracker drift and real hand motion (see draw_options).
Base: True Vectorized 2-Camera Forward-Projected Stereo 3D Simulator (18-ch, MAX_STEPS=640).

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


def one_cam_fill(sl, cam_v, L, x_hat, y_hat, d_hat, lam1, n):
    """One camera: cap ray + barrel plane + pen length + nib on the paper leave one unknown per frame (the lean psi inside
    the barrel plane). Batch smoother over the gap, tied to the two-camera frames on both sides (what an EKF + RTS does)."""
    from scipy.optimize import least_squares
    cam, v, nn, vq = cam_v
    a, b = sl.start, sl.stop
    if a < 2 or b + 1 >= n: return
    x_old, y_old = x_hat[a:b].copy(), y_hat[a:b].copy()
    e0 = v[a:b]; e1 = vq[a:b] - e0 * np.sum(vq[a:b] * e0, 1, keepdims=True); e1 /= np.maximum(1e-9, np.linalg.norm(e1, axis=1, keepdims=True))
    O = cam["O"]; ends_N = np.array([[x_hat[k], y_hat[k]] for k in (a - 2, a - 1, b, b + 1)]); dA, dB = d_hat[a - 1], d_hat[b]
    w = np.linspace(0, 1, b - a + 2)[1:-1, None]; di = dA * (1 - w) + dB * w
    psi0 = np.arctan2(np.sum(di * e1, 1), np.sum(di * e0, 1))
    TA = ends_T(a - 1, x_hat, y_hat, d_hat, L); TB = ends_T(b, x_hat, y_hat, d_hat, L); m = b - a
    lam0 = np.sum((TA * (1 - w) + TB * w - O) * e0, 1)
    def pos(u):
        lam, psi = u[:m] * 10.0, u[m:] * 0.05
        D = np.cos(psi)[:, None] * e0 + np.sin(psi)[:, None] * e1
        return O + lam[:, None] * e0 + L * D, D
    def res(u):
        P, D = pos(u)
        A = np.vstack([ends_N[:2], P[:, :2], ends_N[2:]]); DD = np.vstack([dA, D, dB])
        return np.concatenate([(np.diff(DD, axis=0) / SIG_D).ravel(), (np.diff(A, 2, axis=0) / SIG_A).ravel(), P[:, 2] / 0.8])
    P, D = pos(least_squares(res, np.r_[lam0 / 10.0, psi0 / 0.05], method="lm", max_nfev=4000).x)
    ONE.append(np.hypot(P[:, 0] - x_old, P[:, 1] - y_old))
    x_hat[a:b], y_hat[a:b] = P[:, 0], P[:, 1]
    d_hat[a:b] = D


def ends_T(k, x_hat, y_hat, d_hat, L): return np.array([x_hat[k], y_hat[k], 0.0]) - L * d_hat[k]


SIG_D, SIG_A = 0.02, 0.6      # barrel turn per frame; nib acceleration in mm per frame^2
ONE = []
OPT = {}
STAT = dict(frames=0, par=0)
from wrist_planted import planted_arm
from hand_motion import hand_motion, motion_options

def simulate_stereo_v5(draw, rng: np.random.Generator, wild: bool = True):
    """Forward-project 3D rigid-rod handwriting through 2 pinhole cameras and reconstruct metric stereo nib."""
    q = np.random.default_rng(int(rng.bit_generator.state['state']['state'] % (2**32)))  # own stream, base draws unchanged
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
    if any(k in OPT for k in ('slow', 'dwell', 'uneven')):   # slower writing, short stops where the pen lands or lifts, uneven speed
        dt = np.diff(t_100hz.astype(np.float64), prepend=t_100hz[0]) * OPT.get('slow', 1.0)
        if 'uneven' in OPT:
            w = np.asarray(_smooth_1d(q.normal(0, 1, len(dt)).astype(np.float32), 8.0), np.float64); g = np.exp(OPT['uneven'] * w / max(1e-6, w.std())); dt = dt * g * dt.sum() / max(1e-9, float((dt * g).sum()))
        if 'dwell' in OPT:
            k = np.nonzero(np.diff((down_100hz > 0.5).astype(int)))[0] + 1; dt[k] += q.exponential(OPT['dwell'], len(k))
        t_100hz = np.cumsum(dt)
    M = None
    if 'motion' in OPT:      # nib path, timing and barrel direction of a hand that hops, turns and reaches back
        M = hand_motion(draw, q, OPT['motion'])
        if M is None: return None
        (x, y, z), t_100hz, down_100hz, h, speed_mult = M['N'].T, M['t'], M['down'], M['h'], 1.0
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
    if OPT.get('hand') and hand_r < 0.75:
        xa, ya = (np.asarray(a, np.float64) for a in planted_arm(x60, y60, down60, h, q, creep=float(q.uniform(0.0, 0.3 if hand_r < 0.5 else 0.6))))

    # Handedness: 88% right-handed (cap leans toward +x/+y), 12% left-handed
    left_hand = wild and (rng.random() < 0.12)
    lx = (U(-0.34, -0.06) if left_hand else U(0.06, 0.34)) if wild else 0.16
    ly = U(0.30, 0.62) if wild else 0.46
    if 'lean' in OPT: ly = min(0.80, ly * OPT['lean'])
    lz = math.sqrt(max(0.25, 1.0 - lx * lx - ly * ly))

    # Upward unit vector v_up (nib -> cap) pivots opposite nib relative to knuckle anchor!
    vux = lx - (x60 - xa) / (rho_x * L_true)
    vuy = ly - (y60 - ya) / (rho_y * L_true)
    vuz = np.full(n, lz, dtype=np.float64)
    vun = np.maximum(1e-6, np.sqrt(vux * vux + vuy * vuy + vuz * vuz))
    # Barrel direction d_true points DOWN from cap -> nib: T = N - L * d_true
    d_true = np.stack([-vux / vun, -vuy / vun, -vuz / vun], axis=1)
    if M is not None:
        d_true = -np.stack([np.interp(tc, M['t'], M['v'][:, k]) for k in range(3)], axis=1)
        d_true /= np.linalg.norm(d_true, axis=1, keepdims=True); L_true = M['L']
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
    dt_sync = 0.0 if not wild else float(rng.normal(0.0, 0.0014))
    if 'sync' in OPT: dt_sync = OPT['sync'] * (1 if q.random() < .5 else -1)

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

    if 'noise' in OPT: px_std1, px_std2, ang_std1, ang_std2 = (OPT['noise'] * v for v in (px_std1, px_std2, ang_std1, ang_std2))
    p1_m = p1_m + rng.normal(0.0, px_std1, p1_m.shape)
    p2_m = p2_m + rng.normal(0.0, px_std2, p2_m.shape)

    # Slow longitudinal click-height aperture slip along Cam 2 barrel (du2 drift)
    if wild:
        du2_slip = _smooth_1d(rng.normal(0.0, 1.0, n).astype(np.float32), 14.0).astype(np.float64) * U(0.0, 5.0)
        p2_m = p2_m + u2_m * du2_slip[:, None]

    dr1 = dr2 = 0.0
    if 'drift' in OPT:
        across, along, deg, tau = OPT['drift']
        def ou(sd):
            a = math.exp(-1.0 / max(1.0, tau * n / max(1e-3, t_total))); e = q.normal(0.0, sd * math.sqrt(1 - a * a), n); v = q.normal(0.0, sd); o = np.empty(n)
            for i in range(n): v = a * v + e[i]; o[i] = v
            return o
        for p_, u_ in ((p1_m, u1_m), (p2_m, u2_m)):
            al, ac = ou(along), ou(across); p_ += u_ * al[:, None] + np.stack([-u_[:, 1], u_[:, 0]], 1) * ac[:, None]
        dr1, dr2 = ou(math.radians(deg)), ou(math.radians(deg))
    # Angular noise + bursty hand-shortened barrel spans (3x angle variance)
    ang_n1 = rng.normal(0.0, ang_std1, n) + dr1
    ang_n2 = rng.normal(0.0, ang_std2, n) + dr2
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
    good_d = sin_ang > (0.08 if OPT.get('par') else 0.06)
    STAT['frames'] += n; STAT['par'] += int((~good_d).sum())
    d_hat = np.where(good_d[:, None], d_hat / np.maximum(1e-6, sin_ang[:, None]), d_true)
    if OPT.get('par') and not good_d.all():   # hold the last good direction instead of the true one
        if not good_d.any(): return None
        ix = np.maximum.accumulate(np.where(good_d, np.arange(n), -1)); ix[ix < 0] = int(np.argmax(good_d)); d_hat = d_hat[ix]
    # Disambiguate sign: always points DOWN toward nib (aligned with vq1 - v1)
    flip = np.sum(d_hat * (vq1 - v1), axis=1) < 0
    d_hat = np.where(flip[:, None], -d_hat, d_hat)

    # 8. REAL Step-2 pen-length calibration error (N_hat = T_hat + (1 + eps_L)*L*d_hat) -> authentic finger/arm shift!
    eps_L = 0.0 if not wild else U(-0.075, 0.075)
    if 'len' in OPT: eps_L = OPT['len'] * (1 if q.random() < .5 else -1)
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

    if 'plane' in OPT:
        a, b = q.uniform(0, 2 * np.pi), OPT['plane']
        z_hat = z_hat + math.tan(math.radians(b)) * (x_hat * math.cos(a) + y_hat * math.sin(a)) + (0.3 * b) * (1 if q.random() < .5 else -1)
    # 9. Authentic plane-projected 1-camera occlusion spans (shifts lifted pen along lean onto z=0!)
    z_valid = np.ones(n, dtype=np.float64)
    if (wild or OPT.get('occ')) and n > 28 and rng.random() < (1.0 if OPT.get('occ') else 0.55):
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
            if OPT.get('onecam'):   # solve from ONE camera's measured ray, barrel plane and pen length, nib on the paper
                one_cam_fill(sl, (cam1, v1, n1, vq1) if q.random() < .5 else (cam2, v2, n2, vq2), L_est, x_hat, y_hat, d_hat, lam1, n)

    if OPT.get('loss'):   # tracker loses the pen in both views: frames are missing
        keep = np.ones(n, dtype=bool)
        for _ in range(int(q.integers(1, 1 + max(1, round(OPT['loss'] * t_total / 1.0))) if OPT['loss'] < 9 else 1)):
            s0 = int(q.integers(3, n - 5)); keep[s0:s0 + int(q.integers(5, 21))] = False
        if keep.sum() < 14: keep[:] = True
        x_hat, y_hat, z_hat = x_hat[keep], y_hat[keep], z_hat[keep]
        d_hat, miss_mm, z_valid, tc, down60 = d_hat[keep], miss_mm[keep], z_valid[keep], tc[keep], down60[keep]
        n = len(tc)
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



MIX = dict(hand=1, par=1, len=.03, sync=.004, plane=1.)
TIMING = dict(slow=2.6, dwell=.07, uneven=.5)                              # about 0.6 s per letter
DRIFT = (.5, 1.2, .3, .6)                                                  # px across, px along the barrel, degrees, seconds
MOTION = dict(h=5., pen=140., lift=2.8, xs=1., rho=.75, rhoy=.75, rhoz=1., turn=.4, hand="between", creep=.1, lx=.35, ly=.48,   # middle of the training ranges
              sec=.5, profile=.8, pause=.05, uneven=.3, wander=.4, jump=.2, reach=7., reach_y=.5, reach_z=2.5, travel=.22, back=.4)
EVAL_VIEWS = [("std", dict(), True), ("wild", dict(wild=True), False), ("user", dict(opt=dict(MIX, **TIMING, drift=DRIFT)), True),
              ("motion", dict(opt=dict(MIX, motion=MOTION, drift=DRIFT)), True)]
SHARES = dict(old=.20, wide=.25, motion=.55)                               # v5 physics as shipped / wider rig and timing / that plus hand motion


def draw_options(rng, motion=False):
    """One writer and rig. The ranges are wide on purpose: no writer can be modelled exactly."""
    o = dict(hand=1, par=1)
    if rng.random() < .6: o["onecam"] = 1
    if rng.random() < .45: o["loss"] = float(rng.uniform(.3, 1.2))         # both cameras lose the pen, times per second
    if rng.random() < .7: o["noise"] = float(rng.uniform(.8, 2.2))
    if rng.random() < .5: o["sync"] = float(abs(rng.normal(0, .005)))      # seconds
    if rng.random() < .5: o["plane"] = float(rng.uniform(0, 1.5))          # degrees
    if rng.random() < .5: o["lean"] = float(rng.uniform(.9, 1.4))
    if motion: o["motion"] = motion_options(rng)
    elif rng.random() < .75: o.update(slow=float(np.exp(rng.uniform(0, 1.3))), dwell=float(rng.uniform(0, .12)), uneven=float(rng.uniform(0, .8)))
    if rng.random() < .65: o["drift"] = (float(min(2.5, abs(rng.normal(0, .8)))), float(min(6., abs(rng.normal(0, 2.)))), float(min(1.2, abs(rng.normal(0, .4)))), float(np.exp(rng.uniform(np.log(.2), np.log(2.)))))
    return o


def features(sim, clock=False):
    xy, z, t_sec, d_page, miss_mm, zv, z_thr, down = sim
    return extract_stereo_18ch(xy, z, t_sec, d_page=d_page, miss_mm=miss_mm, z_valid=zv, z_thresh_mm=z_thr, step_ratio=STEP_RATIO_STEREO, max_steps=MAX_STEPS, return_clock=clock), down


def train_sample(draw, rng):
    OPT.clear()
    r = rng.random()
    if r >= SHARES['old']: OPT.update(draw_options(rng, motion=r >= SHARES['old'] + SHARES['wide']))
    sim = simulate_stereo_v5(draw, rng, wild=bool(rng.random() < 0.85)); OPT.clear()
    if sim is None: return None
    (f, cum, g), down = features(sim, True)
    if f is None: return None
    return apply_spec_augment(f, rng), (np.interp(g, cum, down.astype(np.float64)) >= 0.5).astype(np.float32)


def eval_sample(draw, seed, wild=False, opt=None):
    OPT.clear(); OPT.update(opt or {}); sim = simulate_stereo_v5(draw, np.random.default_rng(seed), wild=wild); OPT.clear()
    return None if sim is None else features(sim)[0]
