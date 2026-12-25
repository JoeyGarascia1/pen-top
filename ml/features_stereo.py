"""PenTop v4-Stereo 12-channel metric nib + height feature extractor.
Exact mirror of js/features-stereo.js (verified by ml/test_stereo_parity.py).

Channels (F = 12):
  0-1  dx/H, dy/H           metric nib step normalized by line height H
  2    (y - y_med)/H        vertical position relative to line median
  3-4  cos_t, sin_t         unit stroke direction
  5-6  cos_dt, sin_dt       turn cosine and sine
  7    log1p(v/v_med)/3     relative nib speed
  8    log1p(dt/mean_dt)/3  dwell timing
  9    z_mm / H             metric nib height above paper (0 when z_valid=False)
  10   dz_mm / H            metric vertical lift step (0 when z_valid=False)
  11   soft_pen_down        sigmoid((z_thresh - z_mm)/0.4); 0.5 when z_valid=False
"""
import math
import numpy as np

F_STEREO = 12
STEP_RATIO_STEREO = 0.16
MAX_STEPS_STEREO = 448
JUMP_CAP_H = 3.0


def pct(v, q):
    v = np.sort(np.asarray(v, np.float64))
    i = (len(v) - 1) * q
    lo = int(math.floor(i))
    hi = min(len(v) - 1, lo + 1)
    return float(v[lo] * (1.0 - (i - lo)) + v[hi] * (i - lo))


def extract_stereo_12ch(
    xy_mm,
    z_mm,
    t_sec,
    z_valid=None,
    z_thresh_mm=1.0,
    step_ratio=STEP_RATIO_STEREO,
    max_steps=MAX_STEPS_STEREO,
    return_clock=False,
):
    """Extract (T, 12) float32 features from metric stereo nib (x_mm, y_mm, z_mm, t_sec)."""
    xy = np.asarray(xy_mm, np.float64)
    z = np.asarray(z_mm, np.float64)
    t = np.asarray(t_sec, np.float64)
    N = len(xy)
    if N < 4:
        return (None, None, None) if return_clock else None

    zv = np.ones(N, np.float64) if z_valid is None else np.asarray(z_valid, np.float64)
    x = xy[:, 0]
    y = xy[:, 1]

    # Robust line height H from pen-down samples (falls back to all samples if too few)
    down_mask = (zv > 0.5) & (z < z_thresh_mm)
    y_scale = y[down_mask] if int(down_mask.sum()) >= max(8, int(N * 0.2)) else y
    y_med = pct(y_scale, 0.5)
    H = pct(y_scale, 0.9) - pct(y_scale, 0.1)
    if H < 1.0:
        H = max(2.0, float(x.max() - x.min()) * 0.15)

    # Arc-length resampling clock (cap giant inter-word jumps so they don't consume steps)
    seg_raw = np.hypot(np.diff(x), np.diff(y))
    dt = np.maximum(1e-3, np.diff(t))
    v = seg_raw / dt
    v = np.concatenate([v[:1], v])
    seg_clk = np.minimum(seg_raw, JUMP_CAP_H * H)
    cum = np.concatenate([[0.0], np.cumsum(seg_clk)])
    tot = float(cum[-1])
    if tot < H * 0.15:
        return (None, None, None) if return_clock else None

    target_step = max(H * step_ratio, tot / max_steps)
    n = int(max(16, min(max_steps, math.floor(tot / target_step + 0.5) + 1)))

    g = np.arange(n, dtype=np.float64) / (n - 1) * tot
    j = np.clip(np.searchsorted(cum, g, side="left") - 1, 0, N - 2)
    d = cum[j + 1] - cum[j]
    w = np.where(d > 0, np.clip((g - cum[j]) / np.where(d > 0, d, 1.0), 0.0, 1.0), 0.0)
    I = lambda a: a[j] + (a[j + 1] - a[j]) * w

    rx = I(x)
    ry = I(y)
    rz = I(z)
    rzv = I(zv)
    rv = I(v)
    rt = I(t)

    D = lambda a: np.concatenate([[a[1] - a[0]], np.diff(a)])
    dx = D(rx)
    dy = D(ry)
    dz = D(rz)
    dt_step = D(rt)

    mag = np.maximum(1e-6 * H, np.hypot(dx, dy))
    ct = dx / mag
    st = dy / mag
    cd = np.ones(n, dtype=np.float64)
    sd = np.zeros(n, dtype=np.float64)
    cd[1:] = np.clip(ct[:-1] * ct[1:] + st[:-1] * st[1:], -1.0, 1.0)
    sd[1:] = np.clip(ct[:-1] * st[1:] - st[:-1] * ct[1:], -1.0, 1.0)

    pos = rv[rv > 1e-6]
    med_v = pct(pos, 0.5) if len(pos) else 1.0
    mean_dt = max(1e-4, float((rt[-1] - rt[0]) / (n - 1)))

    valid_z = rzv > 0.5
    # Smooth sigmoid soft_pen_down: 1.0 on paper (z=0), 0.5 at z=z_thresh, ~0.07 at z=z_thresh+1mm
    z_arg = np.clip((rz - z_thresh_mm) / 0.4, -20.0, 20.0)
    soft_pd = 1.0 / (1.0 + np.exp(z_arg))

    f = np.zeros((n, F_STEREO), dtype=np.float64)
    f[:, 0] = np.clip(dx / H, -2.0, 2.0)
    f[:, 1] = np.clip(dy / H, -2.0, 2.0)
    f[:, 2] = np.clip((ry - y_med) / H, -2.5, 2.5)
    f[:, 3] = ct
    f[:, 4] = st
    f[:, 5] = cd
    f[:, 6] = sd
    f[:, 7] = np.clip(np.log1p(rv / max(1e-6, med_v)), 0.0, 3.0) / 3.0
    f[:, 8] = np.clip(np.log1p(np.maximum(0.0, dt_step) / mean_dt), 0.0, 3.0) / 3.0
    f[:, 9] = np.where(valid_z, np.clip(rz / H, -0.5, 2.5), 0.0)
    f[:, 10] = np.where(valid_z, np.clip(dz / H, -1.5, 1.5), 0.0)
    f[:, 11] = np.where(valid_z, soft_pd, 0.5)

    out = f.astype(np.float32)
    if return_clock:
        return out, cum, g
    return out
