#!/usr/bin/env python3
"""Focal length & distortion of a camera from a clip of a hand-held printed checkerboard.
usage: python3 board_focal.py clip.webm [more clips] [--corners 9x6] [--k2]
Prints f/width and a single-line JSON block for PenTop Settings or retrack.mjs --intrinsics.
9x6 = INNER corners, i.e. a board of 10 x 7 squares. The square size does not matter here."""
import json, sys, cv2, numpy as np

args = sys.argv[1:]
nx, ny = 9, 6
use_k2 = False
clips = []
idx = 0
while idx < len(args):
    if args[idx] == '--corners' and idx + 1 < len(args):
        nx, ny = map(int, args[idx + 1].split('x'))
        idx += 2
    elif args[idx] == '--k2':
        use_k2 = True
        idx += 1
    elif args[idx].startswith('--'):
        idx += 1
    else:
        clips.append(args[idx])
        idx += 1

g = np.zeros((nx * ny, 3), np.float32)
g[:, :2] = np.mgrid[:nx, :ny].T.reshape(-1, 2)


def open_video(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(str(path))
    return cap


def focal(P, wh, k1=True, k2=False):
    fl = (
        cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K3
        | cv2.CALIB_USE_INTRINSIC_GUESS
        | (0 if k1 else cv2.CALIB_FIX_K1)
        | (0 if k2 else cv2.CALIB_FIX_K2)
    )
    w, h = wh
    e, K, d, rv, _ = cv2.calibrateCamera(
        [g] * len(P),
        P,
        wh,
        np.array([[0.75 * w, 0, w / 2], [0, 0.75 * w, h / 2], [0, 0, 1.0]]),
        np.zeros(5),
        flags=fl,
    )
    return e, K, d, rv


for f in clips:
    cap = open_video(f)
    found = []
    i = -1
    wh = None
    seen = 0
    prev = None
    try:
        while True:
            ok, im = cap.read()
            i += 1
            if not ok:
                break
            q = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            wh = q.shape[::-1]
            if i % 4:
                continue
            seen += 1
            ok, c = cv2.findChessboardCornersSB(q, (nx, ny), cv2.CALIB_CB_NORMALIZE_IMAGE)
            if not ok:
                prev = None
                continue
            c = c.reshape(-1, 2).astype(np.float32)
            mv = np.abs(c - prev).max() if prev is not None else 99
            prev = c
            if mv < 6:
                found.append((mv, c))  # board nearly still: no rolling-shutter shear, no blur
    finally:
        cap.release()
    if len(found) < 8:
        print(f'{f}: board found nearly still in only {len(found)} of {seen} frames looked at. Hold each pose for a second, flat board, good light.')
        continue
    keep = []  # different poses only
    for mv, c in sorted(found, key=lambda x: x[0]):
        if all(np.abs(c - k).mean() > 25 for k in keep):
            keep.append(c)
        if len(keep) >= 30:
            break
    if len(keep) < 6:
        print(f'{f}: only {len(keep)} different poses. Tilt and move the board more.')
        continue
    e, K, d, rv = focal(keep, wh, k1=True, k2=use_k2)
    r = []
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = rng.integers(0, len(keep), len(keep))
        r.append(focal([keep[j] for j in s], wh, k1=True, k2=use_k2)[1][0, 0] / wh[0])
    N = np.array([cv2.Rodrigues(x)[0][:, 2] for x in rv])
    tilt = np.degrees(np.arccos(np.clip(np.abs(N[:, 2]), 0, 1)))
    dv = d.ravel()
    k1_val = float(dv[0]) if len(dv) > 0 else 0.0
    k2_val = float(dv[1]) if (use_k2 and len(dv) > 1) else 0.0
    k_str = f'k1 {k1_val:+.4f}, k2 {k2_val:+.4f}' if use_k2 else f'k1 {k1_val:+.3f}'
    print(
        f'{f}: {wh[0]}x{wh[1]}  f/width = {K[0,0]/wh[0]:.4f} +- {np.std(r):.4f} '
        f'({len(keep)} poses, tilt up to {tilt.max():.0f} deg, fit {e:.2f} px, '
        f'centre {K[0,2]:.0f},{K[1,2]:.0f}, {k_str})'
        + ('' if np.std(r) < 0.01 and tilt.max() > 20 else '  -> UNCERTAIN: tilt the board more (25-40 deg), more poses')
    )
    w_i, h_i = int(wh[0]), int(wh[1])
    f_val = float(K[0, 0])
    cx_val = float(K[0, 2])
    cy_val = float(K[1, 2])
    intr = {
        'w': w_i,
        'h': h_i,
        'fovRatio': round(f_val / w_i, 4),
        'f': round(f_val, 2),
        'cx': round(cx_val, 1),
        'cy': round(cy_val, 1),
        'cxRatio': round(cx_val / w_i, 4),
        'cyRatio': round(cy_val / h_i, 4),
        'k1': round(k1_val, 4),
        'k2': round(k2_val, 4),
    }
    print(f'JSON: {json.dumps(intr)}')
