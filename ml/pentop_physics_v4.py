"""PenTop v4 simulator: nib path -> what the browser tracker measures -> the browser's own maths.

Two halves, kept apart on purpose:
  simulate_tracker(): 3D pen + pinhole webcam -> raw per-frame (tx, ty, ux, uy, angle_valid, lost, t), in image widths.
  browser_points():   line-by-line port of js/kinematics.js (deadband, angle interpolation, smoothing, lever, mirror,
                      y gain, Viterbi pen-up labels, deskew). Checked against the JS by work/parity.py.

phi is the angle between the page and the viewing ray, SIGNED. A webcam facing the writer sees a page propped up by tau
from elevation e at phi = tau - e: propped notebook -> phi > 0, flat notebook -> phi < 0 (page-down is image-UP).
"""
import math
import numpy as np
from pentop_physics_v2 import strokes_to_3d_nib_trajectory, _smooth_1d, apply_spec_augment
from pentop_physics_v3 import extract_11ch_features

HAND_MIX = (("planted", 0.5), ("between", 0.25), ("sliding", 0.25))  # training shares; one writer was measured, so a guess
SHIPPED = dict(minStepNorm=0.0014, postSmoothSigma=0.55, allDown=False)  # browser settings as published
PLANNED = dict(minStepNorm=0.0, postSmoothSigma=0.0, allDown=True)       # settings the app is moving to (default here)


def word_spans(x, down, h, gap=0.7):
    """[start, end) of each run of strokes; a new one starts where a stroke lies more than gap*h right of all ink so far."""
    d = np.r_[0, (down > 0.5).astype(int), 0]
    a, b = np.nonzero(np.diff(d) == 1)[0], np.nonzero(np.diff(d) == -1)[0]
    out, s0, hi, e = [], a[0], x[a[0]:b[0]].max(), b[0]
    for i, j in zip(a[1:], b[1:]):
        if x[i:j].min() - hi > gap * h:
            out.append((s0, e)); s0, hi = i, -np.inf
        hi, e = max(hi, x[i:j].max()), j
    return out + [(s0, e)]


def hand_path(x, y, down, h, mode, U):
    """Where the hand (not the pen) is. sliding: v3's smoothed copy of the nib path. planted: still during a word, one
    quick move to the next. between: also stops inside words and creeps along more."""
    if mode == "sliding":
        sig = U(10, 22)
        return _smooth_1d(x.astype(np.float32), sig), _smooth_1d(y.astype(np.float32), sig)
    gap, creep = (0.7, U(0.0, 0.3)) if mode == "planted" else (U(0.2, 0.6), U(0.2, 0.7))
    n, spans, base = len(x), word_spans(x, down, h, gap), float(np.median(y))
    xa, ya = np.zeros(n), np.zeros(n)
    mid = [0.5 * (x[a:b].min() + x[a:b].max()) for a, b in spans]
    for (a, b), m in zip(spans, mid):
        xa[a:b], ya[a:b] = m + creep * (x[a:b] - m), base + 0.3 * (np.median(y[a:b]) - base)
    xa[:spans[0][0]], ya[:spans[0][0]] = xa[spans[0][0]], ya[spans[0][0]]
    xa[spans[-1][1]:], ya[spans[-1][1]:] = xa[spans[-1][1] - 1], ya[spans[-1][1] - 1]
    for (_, b), (c, _) in zip(spans[:-1], spans[1:]):
        q = np.linspace(0, 1, c - b + 2)[1:-1]
        q = q * q * q * (10 + q * (-15 + 6 * q))
        xa[b:c], ya[b:c] = xa[b - 1] + (xa[c] - xa[b - 1]) * q, ya[b - 1] + (ya[c] - ya[b - 1]) * q
    return _smooth_1d(xa.astype(np.float32), 3.0), _smooth_1d(ya.astype(np.float32), 3.0)


def _retime(step, down, q, o):
    """Slower writing, uneven speed, short stops where the pen lands or lifts."""
    s = step * o.get("slow", 1.0)
    if o.get("uneven"):
        w = np.asarray(_smooth_1d(q.normal(0, 1, len(s)).astype(np.float32), 8.0), float)
        g = np.exp(o["uneven"] * w / max(1e-6, w.std())); s = s * g * s.sum() / float((s * g).sum())
    if o.get("dwell"):
        k = np.nonzero(np.diff((down > 0.5).astype(int)))[0] + 1; s = s.copy(); s[k] += q.exponential(o["dwell"], len(k))
    return s


def _drift(q, n, dur, o):
    """Slow tracker errors: (n, 3) px across, px along the barrel, degrees. drift = (sd across, sd along, sd degrees, seconds)."""
    *sds, tau = o["drift"]
    a, out = math.exp(-1 / max(1.0, tau * n / max(1e-3, dur))), np.empty((n, 3))
    e, v = q.normal(0, 1, (n, 3)) * math.sqrt(1 - a * a), q.normal(0, 1, 3)
    for i in range(n):
        v = a * v + e[i]; out[i] = v
    return out * np.array(sds)


def simulate_tracker(draw, rng, phi_deg=None, clean=False, angle_loss=None, noise=True, off=(), hand=None, opt=None):
    """clean=True: fixed mid-range pose and no augmentation (for evaluation). off: effects to switch off
    for ablation, from {"perspective", "shutter", "blur"}; the random stream is unchanged. opt: {} or None = as before;
    slow, dwell, uneven, lean, drift widen the timing and tracker errors, motion = options of hand_motion.py.
    Returns (samples, config, truth)."""
    opt = opt or {}
    q = np.random.default_rng(int(rng.bit_generator.state["state"]["state"] % (2 ** 32))) if opt else None   # own stream
    nib = strokes_to_3d_nib_trajectory(np.asarray(draw, np.float32), rng, augment=False)
    if nib is None:
        return None
    xyz, _, down, h0 = nib
    U = (lambda a, b: 0.5 * (a + b)) if clean else (lambda a, b: float(rng.uniform(a, b)))
    h = 5.0 if clean else float(np.clip(5.0 * math.exp(rng.normal(0, 0.4)), 2.5, 14.0))
    if hand is None:
        hand = "planted" if clean else str(rng.choice([m for m, _ in HAND_MIX], p=[w for _, w in HAND_MIX]))
    x, y, z = xyz[:, 0] * h / h0, xyz[:, 1] * h / h0, xyz[:, 2] * U(1.2, 4.5) / 2.2
    if not clean:
        x = x * U(0.8, 1.25) + y * U(-0.28, 0.28)
        y = y * U(0.75, 1.25)
        if rng.random() < 0.7:
            u = np.linspace(0, 1, len(x))
            y = y + h * U(-0.18, 0.18) * np.sin(np.pi * u * U(0.5, 1.8) + U(0, 6.28))
    step = np.where(down > 0.5, 0.01 * U(0.8, 1.6), 0.01 * U(1.0, 2.5))
    if hand != "sliding":  # the hand needs time to move to the next word (measured: about 165 ms)
        sp = word_spans(x, down, h)
        for (_, b), (c, _) in zip(sp[:-1], sp[1:]):
            step[b:c] *= U(0.10, 0.30) / step[b:c].sum()
    if opt: step = _retime(step, down, q, opt)
    t = np.cumsum(step) - step[0]

    # The hand carries the pen, the fingers turn it. rho = distance nib to still point / pen length. Measured 0.23-0.66
    # (one writer, planted). rho > 1 means the fingers mostly push instead of turning, so the top follows the nib.
    L = U(125, 160)
    if hand == "sliding":
        rx, ry = (0.43, 0.43) if clean else (1 / U(0.35, 4.0), 1 / U(0.8, 4.5))
    else:
        rx = U(0.18, 0.70)
        ry = rx * U(0.7, 1.4)
    xa, ya = hand_path(x, y, down, h, hand, U)
    lx, ly = (0.15 if clean else U(-0.32, 0.38)), U(0.30, 0.70)
    if 'lean' in opt: ly = min(ly * opt['lean'], 0.88)
    lz = math.sqrt(max(0.15, 1 - lx * lx - ly * ly))
    v = np.stack([lx - (x - xa) / (rx * L), ly - (y - ya) / (ry * L), np.full(len(x), lz)], 1)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    N = np.stack([x, y, z], 1)
    if "motion" in opt:
        from hand_motion import hand_motion
        M = hand_motion(draw, q, opt["motion"])
        if M is None: return None
        t, N, v, down, h, L = (M[k] for k in ("t", "N", "v", "down", "h", "L")); x, y, z = N.T

    if phi_deg is None:
        phi_deg = 45.0 if clean else (U(22, 68) if rng.random() < 0.6 else -U(12, 40))
    s, c = math.sin(math.radians(phi_deg)), math.cos(math.radians(phi_deg))
    Z0, fw = U(290, 600), 1.0 / (2 * math.tan(math.radians(U(56, 72)) / 2))  # distance (mm), focal length (widths)
    roll = 0.0 if clean else math.radians(U(-9, 9))
    X0, Y0 = (0.0, 0.0) if clean else (U(-0.15, 0.15) * Z0 / fw, U(-0.08, 0.08) * Z0 / fw)

    if "perspective" in off:
        Z0, fw, X0, Y0 = Z0 * 200, fw * 200, X0, Y0

    def project(P):  # writer-facing pinhole camera: mirrored x, y down
        cx, cy = X0 - P[:, 0], Y0 + P[:, 1] * s - P[:, 2] * c
        depth = Z0 + P[:, 1] * c + P[:, 2] * s
        px, py = fw * cx / depth, fw * cy / depth
        return np.stack([0.5 + px * math.cos(roll) - py * math.sin(roll), 0.35 + px * math.sin(roll) + py * math.cos(roll)], 1)

    top3 = N + L * v
    top, shaft = project(top3), project(top3 - 45.0 * v)  # the tracker fits ~45 mm of barrel below the cap
    nib2 = project(N)

    # Camera: 30 fps is what the real tracks show; exposure averages the motion, rolling shutter delays lower rows.
    r = rng.random()
    fps = 30.0 if clean or r < 0.7 else (U(15, 29) if r < 0.8 else U(31, 60))
    n = max(8, int(t[-1] * fps))
    tc = np.linspace(0, t[-1], n)
    if not clean:
        tc = np.sort(np.clip(tc + rng.uniform(-0.03, 0.03, n) / fps, 0, t[-1]))
    expo, readout = U(0.004, 0.6 / fps), U(0.008, 0.028)
    expo, readout = expo * ("blur" not in off), readout * ("shutter" not in off)
    lag = readout * float(np.median(np.abs(shaft[:, 1] - top[:, 1]))) * 16 / 9
    at = lambda a, d: np.mean([np.interp(tc + d + q * expo, t, a) for q in (-0.4, 0.0, 0.4)], axis=0)
    T = np.stack([at(top[:, i], 0.0) for i in (0, 1)], 1)
    D = np.stack([at(shaft[:, i], lag) for i in (0, 1)], 1) - T
    if noise:
        # measured while writing: 0.65 px x, 0.35 px y, 0.25 deg white, plus slow tremor of about 1 px and 0.3 deg
        T = T + rng.normal(0, 1, T.shape) * np.array([U(0.15, 0.9), U(0.1, 0.6)]) / 1280
        slow = np.stack([_smooth_1d(rng.normal(0, 1, n).astype(np.float32), 6.0) for _ in range(3)], 1) * 4.6
        T = T + slow[:, :2] * U(0.0, 1.2) / 1280
    dang = 0.0
    if "drift" in opt:
        e = _drift(q, n, t[-1], opt); w = D / np.maximum(1e-9, np.linalg.norm(D, axis=1, keepdims=True))
        T = T + (np.stack([-w[:, 1], w[:, 0]], 1) * e[:, :1] + w * e[:, 1:2]) / 1280; dang = np.radians(e[:, 2])
    ang = dang + np.arctan2(D[:, 0], D[:, 1]) + ((rng.normal(0, math.radians(U(0.1, 0.6)), n) + slow[:, 2] * math.radians(U(0.0, 0.4)) + math.radians(U(-8, 8))) if noise else 0.0)

    # Barrel-angle loss: the published tracker loses over 90% on real clips, the replacement 0-4%. Train for both.
    if angle_loss is None:
        angle_loss = 0.0 if clean else (0.0 if rng.random() < 0.6 else (1.0 if rng.random() < 0.35 else U(0.02, 0.9)))
    av = np.abs(ang) <= math.radians(70)
    if angle_loss >= 1:
        av[:] = False
    elif angle_loss > 0:
        burst = _smooth_1d(rng.normal(0, 1, n).astype(np.float32), 2.0)
        av &= burst > np.quantile(burst, angle_loss)
    ux, uy, last = np.zeros(n), np.ones(n), (0.0, 1.0)
    for i in range(n):  # the tracker repeats its last good angle when a fit fails
        if av[i]:
            last = (math.sin(ang[i]), math.cos(ang[i]))
        ux[i], uy[i] = last
    lost = np.zeros(n, bool)
    if not clean and n > 20 and rng.random() < 0.35:
        for _ in range(int(rng.integers(1, 3))):
            i = int(rng.integers(3, n - 5)); lost[i:i + int(rng.choice([1, 1, 2, 3, 6, 10]))] = True

    deg = max(10.0, min(90.0, abs(phi_deg) * (1.0 if clean else U(0.8, 1.2))))
    cfg = dict(mirrorX=True, invertY=phi_deg < 0, yGain=round(min(3.2, 1 / max(0.15, math.sin(math.radians(deg)))), 2),
               leverLengthPx=0.0, liftThresholdPx=3.5, deskewLines=True, **PLANNED)
    m = np.linalg.norm(nib2 - top, axis=1)
    mid = top3 - 22.0 * v  # apparent barrel width goes as 1/depth there (not used by the browser today)
    width = np.interp(tc, t, Z0 / (Z0 + mid[:, 1] * c + mid[:, 2] * s))
    truth = dict(nib=np.stack([np.interp(tc, t, nib2[:, i]) for i in (0, 1)], 1), down=np.interp(tc, t, down) >= 0.5,
                 page=np.stack([np.interp(tc, t, a) for a in (x, y)], 1), lever_px=320 * float(np.median(m)), width=width, h=h, phi=phi_deg, hand=hand, word_x=x, word_t=t, word_down=down)
    return dict(tx=T[:, 0], ty=T[:, 1], ux=ux, uy=uy, av=av, lost=lost, t=tc * 1000.0), cfg, truth


def _smooth_js(a, t, pos, sigma):
    """zeroPhaseSmoothSeries: truncated at the ends, 220 ms reach. pos leaves a hole for each gap marker; like the JS,
    the kernel skips the marker itself but still reaches across a short gap (its comment says otherwise)."""
    r, n = max(1, min(4, math.ceil(sigma * 2.5))), int(pos[-1]) + 1
    A, Tm, ok = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    A[pos], Tm[pos], ok[pos] = a, t, True
    num, den = np.zeros(n), np.zeros(n)
    for k in range(-r, r + 1):
        w = math.exp(-(k * k) / (2 * sigma * sigma))
        i = np.arange(max(0, -k), min(n, n - k))
        i = i[ok[i] & ok[i + k] & (np.abs(Tm[i + k] - Tm[i]) <= 220)]
        num[i] += w * A[i + k]; den[i] += w
    return num[pos] / den[pos]


def _viterbi(x, y, t, lift, med, thr):
    """runViterbiOnSegment: 1 = pen down."""
    n = len(x)
    if n < 3:
        return np.ones(n, bool)
    dx, dy = np.diff(x), np.diff(y); la = np.hypot(dx, dy)
    sp = np.r_[0.0, la / np.maximum(0.01, np.diff(t) / 1000)] / max(1e-4, med)
    cu = np.zeros(n); ok = (la[:-1] > 1e-4) & (la[1:] > 1e-4)
    cu[1:-1][ok] = np.arccos(np.clip((dx[:-1] * dx[1:] + dy[:-1] * dy[1:])[ok] / (la[:-1] * la[1:])[ok], -1, 1))
    ln = lift / max(2.0, thr * 0.75)
    up = np.where(sp > 1.75, (sp - 1.75) * 0.95, -0.45) + np.maximum(0, 1 - cu / 0.8) * 0.55 + np.where(ln > 0.7, (ln - 0.7) * 1.4, -0.35)
    dn = np.where(sp <= 1.65, 0.55, -0.45) + np.where(cu > 0.35, 0.7, 0) + np.where(ln < 0.65, 0.45, -0.6)
    a, b, up, dn = 0.0, -1.5, up.tolist(), dn.tolist()
    sd, du, su, ud = math.log(0.92), math.log(0.08), math.log(0.84), math.log(0.16)
    b0, b1 = [0] * n, [0] * n
    for k in range(1, n):
        p, q, r, s = a + sd, b + ud, a + du, b + su
        b0[k], b1[k] = int(p < q), int(s >= r)
        a, b = max(p, q) + dn[k], max(r, s) + up[k]
    st, out = int(a < b), np.zeros(n, bool)
    for k in range(n - 1, -1, -1):
        out[k] = st == 0
        st = b1[k] if st else b0[k]
    return out


def browser_points(S, cfg, aspect=0.5625):
    """Port of ingestTracking + getProcessedLinePoints for one uncalibrated line in 'hmm' mode, no auto-wrap."""
    lev, thr = cfg["leverLengthPx"], cfg["liftThresholdPx"]
    keep, seg, lift, base, prev, seg_id, gap = [], [], [], None, None, 0, False
    last = None
    for i in range(len(S["t"])):
        if S["lost"][i]:
            if keep and not gap:
                seg_id += 1; last = None
            gap = True
            continue
        tx, ty, ux, uy, tm = S["tx"][i], S["ty"][i], S["ux"][i], S["uy"][i], S["t"][i]
        dt = 0.033 if prev is None else max(0.008, min(0.25, (tm - prev) / 1000))
        prev, ref = tm, ty * 320 + uy * lev
        if base is None: base = ref
        else: base += (ref - base) * (1 - math.exp(-dt / (0.12 if ref > base else 4.0)))
        gap = False
        if last is None or math.hypot(tx - last[0], ty - last[1]) >= cfg["minStepNorm"] or \
                (S["av"][i] and math.hypot(ux - last[2], uy - last[3]) >= 0.012):
            keep.append(i); seg.append(seg_id); lift.append(max(0.0, base - ref)); last = (tx, ty, ux, uy)
    k = np.array(keep, int)
    if len(k) < 4:
        return None
    seg, lift, t, av = np.array(seg), np.array(lift), S["t"][k], S["av"][k]
    # Missing angles: straight line between valid neighbours (by sample index, gap markers count as one sample).
    pos = np.arange(len(k)) + seg
    if av.any():
        ux, uy = (np.interp(pos, pos[av], S[q][k][av]) for q in ("ux", "uy"))
        f = int(np.argmax(av)); ux[:f], uy[:f] = ux[f], uy[f]
    else:
        ux, uy = S["ux"][k].copy(), S["uy"][k].copy()
    cols = [S["tx"][k].copy(), S["ty"][k].copy(), ux, uy]
    runs = [np.nonzero(seg == q)[0] for q in np.unique(seg)]
    if cfg["postSmoothSigma"] > 0.1:
        cols = [_smooth_js(a, t, pos, cfg["postSmoothSigma"]) for a in cols]
    tx, ty, ux, uy = cols
    um = np.hypot(ux, uy); um[um == 0] = 1; ux, uy = ux / um, uy / um
    x, y = tx + ux * lev / 320, ty + uy * lev / 320
    if cfg["mirrorX"]: x, ux = 1 - x, -ux
    if cfg["invertY"]: y, uy = aspect - y, -uy
    y = aspect / 2 + (y - aspect / 2) * cfg["yGain"]
    down = np.ones(len(k), bool)
    if len(k) + seg[-1] >= 12 and not cfg.get("allDown"):
        sp = np.concatenate([np.hypot(np.diff(x[r]), np.diff(y[r])) / np.maximum(0.01, np.diff(t[r]) / 1000) for r in runs])
        sp = np.sort(sp[sp > 1e-4])
        if len(sp) >= 8:
            med = sp[int(0.5 * (len(sp) - 1))] or 0.05
            for r in runs: down[r] = _viterbi(x[r], y[r], t[r], lift[r], med, thr)
    if cfg["deskewLines"] and down.sum() >= 12:
        xd = x[down]; mx = xd.mean(); sxx = ((xd - mx) ** 2).sum()
        if np.ptp(xd) >= 0.14 and sxx >= 1e-6:
            sl = ((xd - mx) * (y[down] - y[down].mean())).sum() / sxx
            y = y - np.clip(sl, -math.tan(math.radians(15)), math.tan(math.radians(15))) * (x - mx)
    return dict(xy=np.stack([x, y], 1), u=np.stack([ux, uy], 1), t=t / 1000, down=down, idx=k)


def sample_to_v4_features(draw, rng, mode="train", step_ratio=0.19, max_steps=288, browser=None, **sim):
    """mode: "train" (random + time masking), "eval_wild" (random, no masking) or "val_clean" (fixed pose).
    Raw pen top plus unit shaft, no lever. browser: overrides for the browser settings, e.g. SHIPPED."""
    r = simulate_tracker(draw, rng, clean=(mode not in ("train", "eval_wild")), **sim)
    if r is None:
        return None, None
    S, cfg, truth = r
    cfg.update(browser or {})
    P = browser_points(S, cfg)
    if P is None:
        return None, None
    f, _ = extract_11ch_features(P["xy"], P["t"], P["u"], P["down"].astype(np.float32), step_ratio=step_ratio, max_steps=max_steps)
    if f is None:
        return None, None
    # Pen target comes from the true contact state, resampled along the same arc length as the features.
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P["xy"], axis=0).T))]
    rd = (np.interp(np.linspace(0, s[-1], len(f)), s, truth["down"][P["idx"]].astype(float)) >= 0.5).astype(np.float32)
    return (apply_spec_augment(f, rng) if mode == "train" else f), rd
