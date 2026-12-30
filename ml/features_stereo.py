"""PenTop v4-Stereo (12-ch) & v5-Stereo (18-ch) metric nib + 3D barrel feature extractor.
Exact mirror of js/features-stereo.js (verified by ml/test_stereo_parity.py).

Channels 0-11 (v4-Stereo, F = 12):
  0-1   dx/H, dy/H             metric nib step normalized by line height H
  2     (y - y_med)/H          vertical position relative to line median
  3-4   cos_t, sin_t           unit stroke direction
  5-6   cos_dt, sin_dt         turn cosine and sine
  7     log1p(v/v_med)/3       relative nib speed
  8     log1p(dt/mean_dt)/3    dwell timing
  9     z_mm / H               metric nib height above paper (0 when z_valid=False)
  10    dz_mm / H              metric vertical lift step (0 when z_valid=False)
  11    soft_pen_down          sigmoid((z_thresh - z_mm)/0.4); 0.5 when z_valid=False

Channels 12-17 (v5-Stereo extension, F = 18):
  12-14 4*(d_page - med)       median-centered 3D barrel orientation in paper frame (clipped [-2.5, 2.5])
  15-16 10*dd_x, 10*dd_y       3D barrel angular step in paper frame (clipped [-2.5, 2.5])
  17    stereo_quality         z_valid * exp(-clip(miss_mm, 0, 20) / 2.0); 0.0 on 1-cam fallback
"""
import math
import numpy as np

F_STEREO = 12
F_STEREO_V5 = 18
STEP_RATIO_STEREO = 0.16
MAX_STEPS_STEREO = 448
MAX_STEPS_STEREO_V5 = 640
JUMP_CAP_H = 3.0


def pct(v, q):
    v = np.sort(np.asarray(v, np.float64))
    i = (len(v) - 1) * q
    lo = int(math.floor(i))
    hi = min(len(v) - 1, lo + 1)
    return float(v[lo] * (1.0 - (i - lo)) + v[hi] * (i - lo))


def _extract_stereo_core(
    xy_mm,
    z_mm,
    t_sec,
    d_page=None,
    miss_mm=None,
    z_valid=None,
    z_thresh_mm=1.0,
    step_ratio=STEP_RATIO_STEREO,
    max_steps=MAX_STEPS_STEREO,
    in_features=F_STEREO,
    return_clock=False,
):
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
    y_scale = y[down_mask] if int(down_mask.sum()) >= max(10, min(30, int(N * 0.06))) else y
    y_med = pct(y_scale, 0.5)
    H = pct(y_scale, 0.9) - pct(y_scale, 0.1)
    if H < 1.0:
        span = float(x.max() - x.min())
        H = float(np.clip(span * 0.08, 2.5, 8.0)) if math.isfinite(span) else 4.0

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
    z_arg = np.clip((rz - z_thresh_mm) / 0.4, -20.0, 20.0)
    soft_pd = 1.0 / (1.0 + np.exp(z_arg))

    F_dim = F_STEREO_V5 if in_features >= F_STEREO_V5 else F_STEREO
    f = np.zeros((n, F_dim), dtype=np.float64)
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

    if F_dim >= F_STEREO_V5:
        if d_page is not None:
            dp = np.asarray(d_page, np.float64)
            if dp.shape == (N, 3):
                rdx = I(dp[:, 0])
                rdy = I(dp[:, 1])
                rdz = I(dp[:, 2])
                # Re-normalize interpolated unit 3D barrel direction
                dnorm = np.maximum(1e-6, np.sqrt(rdx * rdx + rdy * rdy + rdz * rdz))
                rdx /= dnorm
                rdy /= dnorm
                rdz /= dnorm
                ref_mask = valid_z if int(valid_z.sum()) >= 8 else np.ones(n, dtype=bool)
                mdx = pct(rdx[ref_mask], 0.5)
                mdy = pct(rdy[ref_mask], 0.5)
                mdz = pct(rdz[ref_mask], 0.5)
                f[:, 12] = np.clip(4.0 * (rdx - mdx), -2.5, 2.5)
                f[:, 13] = np.clip(4.0 * (rdy - mdy), -2.5, 2.5)
                f[:, 14] = np.clip(4.0 * (rdz - mdz), -2.5, 2.5)
                f[:, 15] = np.clip(10.0 * D(rdx), -2.5, 2.5)
                f[:, 16] = np.clip(10.0 * D(rdy), -2.5, 2.5)
        if miss_mm is not None:
            mm = np.asarray(miss_mm, np.float64)
            rmiss = I(mm)
        else:
            rmiss = np.full(n, 0.5, dtype=np.float64)
        f[:, 17] = np.where(valid_z, np.exp(-np.clip(rmiss, 0.0, 20.0) / 2.0), 0.0)

    out = f.astype(np.float32)
    if return_clock:
        return out, cum, g
    return out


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
    """Extract (T, 12) float32 features for PenTop v4-Stereo."""
    return _extract_stereo_core(
        xy_mm, z_mm, t_sec,
        d_page=None, miss_mm=None, z_valid=z_valid, z_thresh_mm=z_thresh_mm,
        step_ratio=step_ratio, max_steps=max_steps, in_features=F_STEREO, return_clock=return_clock,
    )


def extract_stereo_18ch(
    xy_mm,
    z_mm,
    t_sec,
    d_page=None,
    miss_mm=None,
    z_valid=None,
    z_thresh_mm=1.0,
    step_ratio=STEP_RATIO_STEREO,
    max_steps=MAX_STEPS_STEREO_V5,
    return_clock=False,
):
    """Extract (T, 18) float32 features for PenTop v5-Stereo (adds Δd_page, δd_xy, stereo_quality)."""
    return _extract_stereo_core(
        xy_mm, z_mm, t_sec,
        d_page=d_page, miss_mm=miss_mm, z_valid=z_valid, z_thresh_mm=z_thresh_mm,
        step_ratio=step_ratio, max_steps=max_steps, in_features=F_STEREO_V5, return_clock=return_clock,
    )
