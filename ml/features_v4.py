"""PenTop v4 features for LIVE geometry: raw pen-top path (lever 0) + unit 2D barrel direction. No pen-down flag, no smoothing, no lever setting.
Exact mirror: js/features-v4.js. Channels (F=19):
 0-6   dx/H dy/H y_rel cos sin cos_turn sin_turn of the REBUILT nib path
 7     speed (as v3)      8-10 barrel tilt x, y, angle step (as v3)      11 dwell: log(1+dt/mean dt)/3
 12-13 raw pen-top step /H                       14-15 barrel swing step, scaled to the top's own fast motion, /H (same length unit)
 16    polarity correlation in [-1,1] (constant)  17 log2 swing scale / H, /4 (constant)
 18    page pose: 1 = flat page (browser invertY on), 0 = propped (constant); the motion alone does not reveal it
Rebuilt path: top + LEVER_K*|slope|*(barrel - median barrel), where slope is this line's regression of fast top motion on fast barrel swing;
on a propped page the part along the barrel, which the angle cannot show, is mirrored about its 0.15 s average. Applied when corr < GATE.
Clock: combined motion of top and barrel, each in units of its own fast motion, so neither line height nor lever sets the step count."""
import math
import numpy as np

F_V4 = 19
SIG_HP, SIG_BASE, SIG_H, SIG_SM = 0.12, 0.15, 0.30, 0.6   # seconds, seconds, seconds, frames
GATE = -0.35                   # rebuild the path when corr < GATE; see report section 1
LEVER_K = 1.75                 # kappa/(kappa-1) for a finger share of 0.6
CLOCK_STEP = 0.54              # combined-motion units per step; about 14 steps per character
JUMP_CAP = 3.0                 # hand jumps between words count at most this much per frame


def smooth(a, s):
    """Gaussian, edge-padded, float64; same kernel radius rule as pentop_physics_v2._smooth_1d."""
    a = np.asarray(a, np.float64)
    if len(a) < 5 or s < 0.25: return a.copy()
    r = max(1, min(25, int(math.ceil(s * 2.5))))
    k = np.exp(-np.arange(-r, r + 1, dtype=np.float64) ** 2 / (2 * s * s)); k /= k.sum()
    return np.convolve(np.pad(a, r, mode="edge"), k, mode="valid")


def pct(v, q):
    v = np.sort(np.asarray(v, np.float64)); i = (len(v) - 1) * q; lo = int(math.floor(i)); hi = min(len(v) - 1, lo + 1)
    return float(v[lo] * (1 - (i - lo)) + v[hi] * (i - lo))


def extract_v4(xy, t_sec, shaft_u=None, y_gain=1.41, max_steps=448, gate=None, flat=False, clock_step=CLOCK_STEP, clock="combined"):
    """xy: (N,2) page coordinates at lever 0 (y already stretched by y_gain). Returns (T,19) float32 or None.
    flat=True (browser: invertY on, notebook lying flat): only x swings opposite the nib, so only x is tested and nothing is mirrored.
    clock="time": same number of steps, but spread evenly over time (a pause counts at most 0.1 s per frame)."""
    xy = np.asarray(xy, np.float64); t = np.asarray(t_sec, np.float64); N = len(xy)
    if N < 4: return None
    dtm = max(1e-3, pct(np.diff(t), 0.5))
    x, y = xy[:, 0], xy[:, 1]
    has = shaft_u is not None and len(shaft_u) == N
    ux = np.asarray(shaft_u[:, 0], np.float64) if has else np.zeros(N)
    uy = np.asarray(shaft_u[:, 1], np.float64) if has else np.ones(N)
    corr, scale, slope, sT, sq = 0.0, 0.0, 0.0, 0.0, 0.0
    if has:
        s = SIG_HP / dtm
        hp = lambda a: smooth(a - smooth(a, s), SIG_SM)
        tx, ty, qx, qy = hp(x), hp(y), hp(ux), hp(uy) * y_gain
        tt, qq = float((tx * tx + ty * ty).sum()), float((qx * qx + qy * qy).sum())
        if tt > 0 and qq > 1e-12: scale = math.sqrt(tt / qq)
        if flat: ty = qy = np.zeros(N)
        c, ct2, cq2 = float((tx * qx + ty * qy).sum()), float((tx * tx + ty * ty).sum()), float((qx * qx + qy * qy).sum())
        if ct2 > 0 and cq2 > 1e-12: corr, slope = c / math.sqrt(ct2 * cq2), c / cq2
    mx, my = pct(ux, 0.5), pct(uy, 0.5)
    wx, wy = ux - mx, (uy - my) * y_gain                      # barrel swing in page units per unit lever
    px, py = x, y
    if scale > 0 and corr < (GATE if gate is None else gate):
        k = LEVER_K * abs(slope); px, py = x + k * wx, y + k * wy
        if not flat:
            m = max(1e-9, math.hypot(mx, my)); ax, ay = mx / m, my / m
            al = (x - smooth(x, SIG_BASE / dtm)) * ax + (y - smooth(y, SIG_BASE / dtm)) / y_gain * ay
            px, py = px - 2 * al * ax, py - 2 * al * ay * y_gain
    ymed = pct(py, 0.5); fy = py - smooth(py, SIG_H / dtm)
    H = 2.56 * math.sqrt(float(((fy - fy.mean()) ** 2).mean()))   # size of fast vertical motion: ignores drift, slope and slow lifts
    if H < 1e-5: H = max(1e-4, float(x.max() - x.min()) * 0.15)
    seg = np.hypot(np.diff(px), np.diff(py)); dt = np.maximum(1e-3, np.diff(t)); v = seg / dt; v = np.concatenate([v[:1], v])
    rms = lambda a, b: math.sqrt(float(((a - smooth(a, SIG_HP / dtm)) ** 2 + (b - smooth(b, SIG_HP / dtm)) ** 2).mean()))
    sT, sq = rms(x, y), rms(wx, wy)
    if sT < 1e-9: return None
    ck = np.minimum(np.hypot(np.diff(x), np.diff(y)) / sT, JUMP_CAP)
    if has and sq > 1e-6: ck = np.hypot(ck, np.hypot(np.diff(wx), np.diff(wy)) / sq)
    cum = np.concatenate([[0.0], np.cumsum(ck)]); tot = float(cum[-1])
    n = int(max(16, min(max_steps, math.floor(tot / clock_step + 0.5) + 1)))
    if clock == "time": cum = np.concatenate([[0.0], np.cumsum(np.minimum(dt, 0.1))]); tot = float(cum[-1])
    # monotone lookup shared with JS: k-th sample, segment index, weight
    g = np.arange(n) / (n - 1) * tot
    j = np.clip(np.searchsorted(cum, g, side="left") - 1, 0, N - 2)
    d = cum[j + 1] - cum[j]; w = np.where(d > 0, np.clip((g - cum[j]) / np.where(d > 0, d, 1), 0, 1), 0.0)
    I = lambda a: a[j] + (a[j + 1] - a[j]) * w
    rx, ry, rtx, rty, rv, rux, ruy, rt = I(px), I(py), I(x), I(y), I(v), I(ux), I(uy), I(t)
    D = lambda a: np.concatenate([[a[1] - a[0]], np.diff(a)])
    dx, dy = D(rx), D(ry); mag = np.maximum(1e-6 * H, np.hypot(dx, dy)); ct, st = dx / mag, dy / mag
    cd = np.ones(n); sd = np.zeros(n)
    cd[1:] = np.clip(ct[:-1] * ct[1:] + st[:-1] * st[1:], -1, 1); sd[1:] = np.clip(ct[:-1] * st[1:] - st[:-1] * ct[1:], -1, 1)
    pos = rv[rv > 1e-9]; med = pct(pos, 0.5) if len(pos) else 1.0
    f = np.zeros((n, F_V4))
    f[:, 0] = np.clip(dx / H, -2, 2); f[:, 1] = np.clip(dy / H, -2, 2); f[:, 2] = np.clip((ry - ymed) / H, -2.5, 2.5)
    f[:, 3], f[:, 4], f[:, 5], f[:, 6] = ct, st, cd, sd
    f[:, 7] = np.clip(np.log1p(rv / med), 0, 3) / 3
    f[:, 11] = np.clip(np.log1p(np.maximum(0, D(rt)) / max(1e-4, (rt[-1] - rt[0]) / (n - 1))), 0, 3) / 3
    f[:, 12] = np.clip(D(rtx) / H, -2, 2); f[:, 13] = np.clip(D(rty) / H, -2, 2)
    if has:
        f[:, 8] = np.clip((rux - pct(rux, .5)) * 4, -2, 2); f[:, 9] = np.clip((ruy - pct(ruy, .5)) * 4, -2, 2)
        th = np.arctan2(rux, ruy); dd = np.diff(th); dd = (dd + np.pi) % (2 * np.pi) - np.pi
        f[1:, 10] = np.clip(dd * 5, -2, 2); f[0, 10] = f[1, 10]
        f[:, 14] = np.clip(D(rux) * scale / H, -2, 2); f[:, 15] = np.clip(D(ruy) * y_gain * scale / H, -2, 2)
        f[:, 16] = corr; f[:, 17] = np.clip(math.log2(max(1e-6, scale / H)) / 4, -1, 1.5) if scale > 0 else 0.0
    f[:, 18] = 1.0 if flat else 0.0
    return f.astype(np.float32)
