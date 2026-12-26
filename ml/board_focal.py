#!/usr/bin/env python3
"""Focal length of a camera from a clip of a hand-held printed checkerboard.
usage: python3 board_focal.py clip.webm [more clips] [--corners 9x6]
Prints f/width for the app (makeIntrinsics(w, h, RATIO)). 9x6 = INNER corners, i.e. a board of 10 x 7 squares. The square size does not matter here."""
import sys, cv2, numpy as np
a = [x for x in sys.argv[1:] if not x.startswith('--')]; nx, ny = 9, 6
if '--corners' in sys.argv: nx, ny = map(int, sys.argv[sys.argv.index('--corners') + 1].split('x')); a = [x for x in a if x != sys.argv[sys.argv.index('--corners') + 1]]
g = np.zeros((nx * ny, 3), np.float32); g[:, :2] = np.mgrid[:nx, :ny].T.reshape(-1, 2)
def focal(P, wh, k1=True):
    fl = cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_USE_INTRINSIC_GUESS | (0 if k1 else cv2.CALIB_FIX_K1)
    w, h = wh; e, K, d, rv, _ = cv2.calibrateCamera([g] * len(P), P, wh, np.array([[.75 * w, 0, w / 2], [0, .75 * w, h / 2], [0, 0, 1.]]), np.zeros(5), flags=fl); return e, K, d, rv
for f in a:
    cap = cv2.VideoCapture(f); found = []; i = -1; wh = None; seen = 0; prev = None
    while True:
        ok, im = cap.read(); i += 1
        if not ok: break
        q = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); wh = q.shape[::-1]
        if i % 4: continue
        seen += 1; ok, c = cv2.findChessboardCornersSB(q, (nx, ny), cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok: prev = None; continue
        c = c.reshape(-1, 2).astype(np.float32); mv = np.abs(c - prev).max() if prev is not None else 99; prev = c
        if mv < 6: found.append((mv, c))  # board nearly still: no rolling-shutter shear, no blur
    if len(found) < 8: print(f'{f}: board found nearly still in only {len(found)} of {seen} frames looked at. Hold each pose for a second, flat board, good light.'); continue
    keep = []  # different poses only
    for mv, c in sorted(found, key=lambda x: x[0]):
        if all(np.abs(c - k).mean() > 25 for k in keep): keep.append(c)
        if len(keep) >= 30: break
    if len(keep) < 6: print(f'{f}: only {len(keep)} different poses. Tilt and move the board more.'); continue
    e, K, d, rv = focal(keep, wh); r = []
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = rng.integers(0, len(keep), len(keep)); r.append(focal([keep[j] for j in s], wh)[1][0, 0] / wh[0])
    N = np.array([cv2.Rodrigues(x)[0][:, 2] for x in rv]); tilt = np.degrees(np.arccos(np.clip(np.abs(N[:, 2]), 0, 1)))
    print(f'{f}: {wh[0]}x{wh[1]}  f/width = {K[0,0]/wh[0]:.4f} +- {np.std(r):.4f} ({len(keep)} poses, tilt up to {tilt.max():.0f} deg, fit {e:.2f} px, centre {K[0,2]:.0f},{K[1,2]:.0f}, k1 {d.ravel()[0]:+.3f})' + ('' if np.std(r) < .01 and tilt.max() > 20 else '  -> UNCERTAIN: tilt the board more (25-40 deg), more poses'))
