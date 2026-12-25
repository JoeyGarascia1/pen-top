"""Arm path measured on real clips: the hand stays put while a word is written (fingers do the work, so the pen top
moves BACKWARDS), then slides to the next word in one quick move (median 5 frames, 165 ms).

Use in pentop_physics_v3.simulate_3d_pentop_v3 instead of
    x_arm = _smooth_1d(x, wrist_sigma); y_arm = _smooth_1d(y, wrist_sigma)
as
    x_arm, y_arm = planted_arm(x, y, pen_down, letter_h_mm, rng, creep=...)
"""
import numpy as np


def word_spans(x, down, letter_h, min_gap=0.45):
    """[start, end) spans separated by pen-up moves of more than min_gap letter heights to the right."""
    down = np.asarray(down) > 0.5
    spans, a, j, n = [], 0, 1, len(x)
    while j < n:
        if not down[j]:
            up = j
            while j < n and not down[j]:
                j += 1
            if j < n and x[j] - x[up - 1] > min_gap * letter_h:
                spans.append((a, up))
                a = j
        j += 1
    spans.append((a, n))
    return spans


def planted_arm(x, y, down, letter_h, rng, creep=None, max_word=6.0, smooth=3.0):
    """creep = share of the word's advance the hand follows (0 = fully planted). Long words are split into several stops."""
    creep = float(rng.uniform(0.0, 0.45)) if creep is None else creep
    n = len(x)
    stops = []
    for a, b in word_spans(x, down, letter_h):
        w = abs(float(x[b - 1] - x[a]))
        k = max(1, int(np.ceil(w / (max_word * letter_h))))
        for c in np.array_split(np.arange(a, b), k):
            if len(c):
                stops.append((c[0], c[-1] + 1))
    xa = np.empty(n, np.float32)
    ya = np.empty(n, np.float32)
    base = float(np.median(y))
    for i, (a, b) in enumerate(stops):
        m = 0.5 * (float(x[a:b].min()) + float(x[a:b].max()))
        xa[a:b] = m + creep * (x[a:b] - m)
        ya[a:b] = base + 0.3 * (float(np.median(y[a:b])) - base)
        if i + 1 < len(stops):  # move during the pen-up gap (minimum jerk)
            c = stops[i + 1][0]
            if c > b:
                s = np.linspace(0, 1, c - b + 2)[1:-1]
                s = s * s * s * (10 + s * (-15 + 6 * s))
                nx = stops[i + 1]
                m2 = 0.5 * (float(x[nx[0]:nx[1]].min()) + float(x[nx[0]:nx[1]].max()))
                xa[b:c] = xa[b - 1] + (m2 + creep * (x[c] - m2) - xa[b - 1]) * s
                ya[b:c] = ya[b - 1] + (base - ya[b - 1]) * s
    r = int(3 * smooth)
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * smooth ** 2))
    k /= k.sum()
    f = lambda v: np.convolve(np.pad(v, r, mode="edge"), k, mode="valid").astype(np.float32)
    return f(xa), f(ya)
