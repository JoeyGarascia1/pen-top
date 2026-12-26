"""How a real hand moves a pen, for both training simulators (plug_v4r.py: one camera, sim_stereo_v6.py: two cameras).

The older physics let the fingers do all the work above a resting hand. Writing filmed with a webcam looks different:
  reach-back   after a jump to the next word the hand lands too far right and the nib reaches back through the air;
  hand share   the pen top follows the hand (rho near 1 or above) more than the fingers (rho well below 1);
  hand turning the barrel swings with the hand's own quick moves;
  hops         the hand also moves between letters, not only between words;
  lifts        the pen is lifted partly by turning it (rhoz), not only straight up;
  timing       0.2-0.8 s per letter, slow where the path bends and where the pen lands or lifts.
Every value is drawn from a wide range (motion_options), never set to one writer's measurement.

hand_motion() returns the nib path and the barrel direction in page millimetres (x right, y down the page, z up).
"""
import math
import numpy as np
from pentop_physics_v2 import strokes_to_3d_nib_trajectory, _smooth_1d
from pentop_physics_v4 import hand_path, word_spans


def motion_options(rng, height=4.8):
    """One writer. height: median letter height in mm."""
    U = lambda a, b: float(rng.uniform(a, b))
    L = lambda a, b: float(np.exp(rng.uniform(math.log(a), math.log(b))))
    left = rng.random() < 0.10
    o = dict(h=float(np.clip(height * math.exp(rng.normal(0, 0.38)), 2.3, 14.0)), pen=U(125, 157), lift=U(1.2, 4.5),
             xs=U(0.80, 1.25), slant=U(-0.26, 0.26), curve=U(-0.15, 0.15), waves=U(0.5, 1.8), phase=U(0, 6.28),
             rho=L(0.20, 1.6), lx=U(-0.45, 0.05) if left else U(-0.10, 0.75), ly=U(0.25, 0.68), creep=U(0, 0.5),
             hand=str(rng.choice(["planted", "between", "sliding"], p=[0.4, 0.4, 0.2])),
             sec=L(0.17, 0.85), profile=U(0, 1.2), pause=U(0, 0.09) if rng.random() < 0.7 else 0.0,
             uneven=U(0, 0.6), wander=U(0, 1.0), jump=U(0.12, 0.32))
    o["rhoy"] = o["rho"] * U(0.7, 1.4)
    if rng.random() < 0.7: o["rhoz"] = U(0.5, 1.6)
    if rng.random() < 0.7: o["turn"] = U(0, 0.8)
    if rng.random() < 0.7: o.update(reach=U(0.5, 14), reach_y=U(-1.5, 2.5), reach_z=U(0.5, 4.5), travel=U(0.12, 0.35), back=U(0.10, 0.70))
    return o


def _ease(m):
    q = np.linspace(0, 1, m + 2)[1:-1]
    return q * q * q * (10 + q * (-15 + 6 * q))


def _reach_back(x, y, z, down, spans, o, rng):
    """Before every word: travel to a point beyond its start, then move back to the start, still in the air."""
    P, D, hops, n = [], [], [], 0
    for i, (a, b) in enumerate(spans):
        land = np.array([x[a] + o["reach"] * rng.uniform(0.4, 1.6), y[a] + o["reach_y"] * rng.uniform(0.4, 1.6), o["reach_z"] * rng.uniform(0.6, 1.4)])
        start, i0 = np.array([x[a], y[a], 0.0]), n
        if i:
            e = spans[i - 1][1] - 1
            q = _ease(18)
            seg = np.array([x[e], y[e], 0.0]) * (1 - q)[:, None] + land * q[:, None]
            seg[:, 2] = land[2] * np.minimum(1, 3 * np.linspace(0, 1, 18))
            P.append(seg); D.append(np.zeros(18)); n += 18
        i1, q = n, _ease(30)
        P.append(land * (1 - q)[:, None] + start * q[:, None]); D.append(np.zeros(30)); n += 30
        hops.append((i0, i1, n))
        P.append(np.stack([x[a:b], y[a:b], z[a:b]], 1)); D.append(down[a:b]); n += b - a
    P = np.concatenate(P)
    return P[:, 0], P[:, 1], P[:, 2], np.concatenate(D), hops


def hand_motion(draw, rng, o, letters=None):
    """draw: (N, 3) strokes. letters: characters in the line (guessed from the ink when unknown).
    Returns dict(t seconds, N (n, 3) nib, v (n, 3) unit vector nib -> pen top, down, h, L) or None."""
    nib = strokes_to_3d_nib_trajectory(np.asarray(draw, np.float32), rng, augment=False)
    if nib is None:
        return None
    xyz, _, down, h0 = nib
    h = o["h"]
    x, y, z = (xyz[:, 0] * h / h0 * o["xs"]).astype(float), (xyz[:, 1] * h / h0).astype(float), (xyz[:, 2] * o["lift"] / 2.2).astype(float)
    if letters is None:
        letters = max(2.0, float(np.ptp(x[down > 0.5])) / o["xs"] / h / 0.62)
    x = x + o.get("slant", 0.0) * -y
    u = np.linspace(0, 1, len(x))
    y = y + h * o.get("curve", 0.0) * np.sin(np.pi * u * o.get("waves", 1.0) + o.get("phase", 0.0))
    spans, hops = word_spans(x, down, h), None
    if o.get("reach"):
        x, y, z, down, hops = _reach_back(x, y, z, down, spans, o, rng)
    n = len(x)

    # Timing
    step = np.where(down > 0.5, 0.012, 0.0175)
    if o["profile"] > 0:                                   # slow in bends (two-thirds power law) and at stroke ends
        dx, dy = np.gradient(_smooth_1d(x.astype(np.float32), 1.0)), np.gradient(_smooth_1d(y.astype(np.float32), 1.0))
        bend = np.abs(np.gradient(np.unwrap(np.arctan2(dy, dx)))) / (np.hypot(dx, dy) + 1e-6)
        ends = np.convolve(np.r_[0, np.abs(np.diff((down > 0.5).astype(int)))], [0.3, 0.7, 1, 0.7, 0.3])[2:2 + n]
        w = np.clip(np.clip(bend * h / 4, 0.02, 20) ** (1 / 3), 0.35, 3) * (1 + 1.5 * ends)
        step = step * (w / np.median(w)) ** o["profile"]
    if o.get("uneven"):
        w = np.asarray(_smooth_1d(rng.normal(0, 1, n).astype(np.float32), 8.0), float)
        step = step * np.exp(o["uneven"] * w / max(1e-6, w.std()))
    air = np.zeros(n, bool)
    if hops is None:
        sp = word_spans(x, down, h)
        for (_, b), (c, _) in zip(sp[:-1], sp[1:]):
            step[b:c] *= o["jump"] / step[b:c].sum(); air[b:c] = True
    else:
        for i0, i1, i2 in hops:
            if i1 > i0: step[i0:i1] = o["travel"] / (i1 - i0)
            step[i1:i2] = o["back"] * rng.uniform(0.7, 1.3) / (i2 - i1); air[i0:i2] = True
    if o["pause"] > 0:
        for i in np.nonzero(np.diff((down > 0.5).astype(int)))[0]:
            step[max(0, i - 1):i + 2] += rng.exponential(o["pause"]) / 3
    step[~air] *= max(0.25, (o["sec"] * letters - step[air].sum()) / step[~air].sum())
    t = np.cumsum(step) - step[0]

    # Where the hand is; it does not move while the nib reaches back
    xa, ya = (np.asarray(a, float) for a in hand_path(x, y, down, h, o["hand"], lambda a, b: 0.5 * (a + b) if o["hand"] == "sliding" else o["creep"]))
    if hops is not None:
        for i0, i1, i2 in hops:
            if i1 == i0:
                xa[:i2], ya[:i2] = xa[i2], ya[i2]; continue
            q = np.linspace(0, 1, i1 - i0); q = q ** 3 * (10 + q * (-15 + 6 * q))
            for a in (xa, ya):
                a[i0:i1] = a[i0 - 1] + (a[i2] - a[i0 - 1]) * q; a[i1:i2] = a[i2]
    drift = np.zeros((2, n))
    if o["wander"] > 0:                                    # the resting hand is never quite still, mm
        k = np.arange(0, n + 8, 8)
        drift = np.stack([_smooth_1d(np.interp(np.arange(n), k, rng.normal(0, 1, len(k))).astype(np.float32), 6.0) for _ in range(2)]) * o["wander"]
    L, lx, ly = o["pen"], o["lx"], o["ly"]
    turn = o.get("turn", 0.0) * (xa - _smooth_1d(xa.astype(np.float32), 40.0)) / L
    lz = math.sqrt(max(0.15, 1 - lx * lx - ly * ly))
    v = np.stack([lx + turn - (x - xa - drift[0]) / (o["rho"] * L), ly - (y - ya - drift[1]) / (o["rhoy"] * L),
                  lz - (z / (o["rhoz"] * L) if o.get("rhoz") else 0.0) * np.ones(n)], 1)
    v[:, 2] = np.maximum(v[:, 2], 0.12)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return dict(t=t, N=np.stack([x - x.mean(), y - np.median(y), z], 1), v=v, down=down, h=h, L=L)
