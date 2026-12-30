/**
 * PenTop Dual-Camera Stereo 3D Engine (`StereoCalibrator` + `StereoReconstructor`)
 *
 * Pure ES module (zero DOM dependencies — identical in browser & Node tests).
 *
 * Coordinate Conventions:
 *  - Each camera i in {1, 2} uses CV axes (+X right, +Y down, +Z forward out of lens).
 *  - Camera 1 (MacBook) is the world origin: O1 = [0, 0, 0], R1 = I.
 *  - Camera 2 (iPhone) maps world -> Cam 2 via: p2 = R * p1 + t, so O2 = -R^T * t.
 *  - Timestamp sync: t_cam1 = t_cam2 - dt0Ms (positive dt0Ms means Cam 2 lags Cam 1).
 *  - Click-height offset du2Px shifts Cam 2's cap pixel along its barrel axis:
 *      (x2', y2') = (x2 + du2Px * ux2, y2 + du2Px * uy2).
 *  - Cap-ray closest approach gives 3D cap T and geometric residual d_miss.
 *  - Barrel-plane intersection (n1 x n2) gives exact 3D unit barrel direction d_hat
 *    pointing DOWN toward the hidden nib, with zero longitudinal aperture error!
 */

const DEG = Math.PI / 180;

// ─── Small 3D Vector & Matrix Math (Float64) ────────────────────────────────

export const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale3 = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross3 = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const norm3 = (a) => Math.hypot(a[0], a[1], a[2]);
export const normalize3 = (a) => {
  const n = Math.hypot(a[0], a[1], a[2]);
  return n > 1e-12 ? [a[0] / n, a[1] / n, a[2] / n] : [0, 0, 1];
};
export const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export function mul3x3(A, B) {
  const C = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    }
  }
  return C;
}

export function mul3x3Vec(A, v) {
  return [
    A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
    A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
    A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
  ];
}

export function mul3x3TVec(A, v) {
  return [
    A[0][0] * v[0] + A[1][0] * v[1] + A[2][0] * v[2],
    A[0][1] * v[0] + A[1][1] * v[1] + A[2][1] * v[2],
    A[0][2] * v[0] + A[1][2] * v[1] + A[2][2] * v[2],
  ];
}

export function transpose3(A) {
  return [
    [A[0][0], A[1][0], A[2][0]],
    [A[0][1], A[1][1], A[2][1]],
    [A[0][2], A[1][2], A[2][2]],
  ];
}

export function det3(A) {
  return (
    A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
    A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
    A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
  );
}

export function rodrigues(w) {
  const th = Math.hypot(w[0], w[1], w[2]);
  if (th < 1e-12) {
    return [
      [1, -w[2], w[1]],
      [w[2], 1, -w[0]],
      [-w[1], w[0], 1],
    ];
  }
  const kx = w[0] / th, ky = w[1] / th, kz = w[2] / th;
  const c = Math.cos(th), s = Math.sin(th), v = 1 - c;
  return [
    [c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s],
    [ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s],
    [kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v],
  ];
}

/**
 * Cyclic Jacobi eigendecomposition for symmetric n x n matrices.
 * Returns eigenvalues sorted DESCENDING and corresponding orthonormal eigenvectors (columns of V).
 */
export function jacobiEigenSymmetric(A, maxSweeps = 60) {
  const n = A.length;
  const M = A.map((row) => Float64Array.from(row));
  const V = Array.from({ length: n }, (_, i) => {
    const row = new Float64Array(n);
    row[i] = 1;
    return row;
  });

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = M[p][q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) maxOff = absApq;
        if (absApq < 1e-15) continue;

        const app = M[p][p], aqq = M[q][q];
        const tau = (aqq - app) / (2 * apq);
        const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        M[p][p] = app - t * apq;
        M[q][q] = aqq + t * apq;
        M[p][q] = M[q][p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const arp = M[r][p], arq = M[r][q];
          M[r][p] = M[p][r] = c * arp - s * arq;
          M[r][q] = M[q][r] = s * arp + c * arq;
        }
        for (let r = 0; r < n; r++) {
          const vrp = V[r][p], vrq = V[r][q];
          V[r][p] = c * vrp - s * vrq;
          V[r][q] = s * vrp + c * vrq;
        }
      }
    }
    if (maxOff < 1e-14) break;
  }

  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => M[b][b] - M[a][a]);
  const values = order.map((idx) => M[idx][idx]);
  const vectors = order.map((idx) => {
    const vec = new Float64Array(n);
    for (let r = 0; r < n; r++) vec[r] = V[r][idx];
    return vec;
  });
  return { values, vectors };
}

/** Exact 3x3 SVD: M = U * diag(S) * V^T with S[0] >= S[1] >= S[2] >= 0. */
export function svd3x3(M) {
  const Mt = transpose3(M);
  const MtM = mul3x3(Mt, M);
  const { values, vectors } = jacobiEigenSymmetric(MtM, 50);
  const S = values.map((v) => Math.sqrt(Math.max(0, v)));
  const V = [
    [vectors[0][0], vectors[1][0], vectors[2][0]],
    [vectors[0][1], vectors[1][1], vectors[2][1]],
    [vectors[0][2], vectors[1][2], vectors[2][2]],
  ];

  // Build U columns from M * v_i / s_i, completing orthonormal basis when rank < 3
  const uCols = [];
  for (let i = 0; i < 3; i++) {
    if (S[i] > 1e-10) {
      const mv = mul3x3Vec(M, [V[0][i], V[1][i], V[2][i]]);
      uCols.push(normalize3(mv));
    } else {
      uCols.push(null);
    }
  }
  if (!uCols[0]) uCols[0] = [1, 0, 0];
  if (!uCols[1]) {
    const ref = Math.abs(uCols[0][0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    uCols[1] = normalize3(cross3(uCols[0], ref));
  } else {
    // Re-orthogonalize u1 against u0
    const proj = dot3(uCols[0], uCols[1]);
    uCols[1] = normalize3(sub3(uCols[1], scale3(uCols[0], proj)));
  }
  if (!uCols[2]) {
    uCols[2] = normalize3(cross3(uCols[0], uCols[1]));
  } else {
    const p0 = dot3(uCols[0], uCols[2]);
    const p1 = dot3(uCols[1], uCols[2]);
    const ortho = sub3(sub3(uCols[2], scale3(uCols[0], p0)), scale3(uCols[1], p1));
    uCols[2] = norm3(ortho) > 1e-9 ? normalize3(ortho) : normalize3(cross3(uCols[0], uCols[1]));
  }
  const U = [
    [uCols[0][0], uCols[1][0], uCols[2][0]],
    [uCols[0][1], uCols[1][1], uCols[2][1]],
    [uCols[0][2], uCols[1][2], uCols[2][2]],
  ];
  return { U, S, V };
}

/** Solve n x n linear system A x = b via Gaussian elimination with partial pivoting. */
function solveLinear(A, b) {
  const n = b.length;
  const M = A.map((row, i) => {
    const r = new Float64Array(n + 1);
    for (let j = 0; j < n; j++) r[j] = row[j];
    r[n] = b[i];
    return r;
  });
  for (let col = 0; col < n; col++) {
    let piv = col, best = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > best) { best = v; piv = r; }
    }
    if (!(best >= 1e-12) || !Number.isFinite(best)) return null;
    if (piv !== col) { const tmp = M[col]; M[col] = M[piv]; M[piv] = tmp; }
    const inv = 1 / M[col][col];
    for (let j = col; j <= n; j++) M[col][j] *= inv;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      if (f === 0) continue;
      for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
    }
  }
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) x[i] = M[i][n];
  return x;
}

function medianSorted(arr) {
  if (!arr.length) return 0;
  const s = Array.from(arr).sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length & 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

// ─── Pinhole + Brown-Conrady Radial Camera Intrinsics & Rays ────────────────

const clampDistK = (v) => Math.max(-0.8, Math.min(0.8, Number.isFinite(v) ? v : 0));

function normalizeCamIntrinsics(cam) {
  if (!cam) return cam;
  return {
    w: cam.w,
    h: cam.h,
    cx: cam.cx,
    cy: cam.cy,
    f: cam.f,
    k1: clampDistK(cam.k1),
    k2: clampDistK(cam.k2),
  };
}

export function makeIntrinsics(w = 1280, h = 720, fovRatio = 0.785, overrides = null) {
  let f = w * fovRatio;
  let cx = w * 0.5;
  let cy = h * 0.5;
  let k1 = 0;
  let k2 = 0;
  if (overrides && typeof overrides === 'object') {
    const hasOvW = Number.isFinite(overrides.w) && overrides.w > 0;
    const hasOvH = Number.isFinite(overrides.h) && overrides.h > 0;
    if (Number.isFinite(overrides.fovRatio) && overrides.fovRatio > 0) {
      f = w * overrides.fovRatio;
    } else if (Number.isFinite(overrides.f) && overrides.f > 0) {
      f = hasOvW ? overrides.f * (w / overrides.w) : overrides.f;
    }
    if (Number.isFinite(overrides.cxRatio) && overrides.cxRatio > 0 && overrides.cxRatio < 1) {
      cx = w * overrides.cxRatio;
    } else if (Number.isFinite(overrides.cx)) {
      cx = hasOvW ? overrides.cx * (w / overrides.w) : overrides.cx;
    }
    if (Number.isFinite(overrides.cyRatio) && overrides.cyRatio > 0 && overrides.cyRatio < 1) {
      cy = h * overrides.cyRatio;
    } else if (Number.isFinite(overrides.cy)) {
      cy = hasOvH ? overrides.cy * (h / overrides.h) : overrides.cy;
    }
    k1 = clampDistK(overrides.k1);
    k2 = clampDistK(overrides.k2);
  }
  return { w, h, cx, cy, f, k1, k2 };
}

export function pixelToNorm(cam, x, y) {
  const xd = (x - cam.cx) / cam.f;
  const yd = (y - cam.cy) / cam.f;
  const k1 = cam.k1 || 0;
  const k2 = cam.k2 || 0;
  if (!k1 && !k2) return [xd, yd];
  const rd = Math.hypot(xd, yd);
  if (rd < 1e-12) return [xd, yd];
  let r = rd;
  for (let i = 0; i < 5; i++) {
    const r2 = r * r;
    const r4 = r2 * r2;
    const fVal = r * (1 + k1 * r2 + k2 * r4) - rd;
    const df = 1 + 3 * k1 * r2 + 5 * k2 * r4;
    if (Math.abs(df) < 1e-6) break;
    const step = fVal / df;
    r = Math.max(0, Math.min(2.5, r - step));
    if (Math.abs(step) < 1e-13) break;
  }
  const scale = r / rd;
  return [xd * scale, yd * scale];
}

export function pixelToRay(cam, x, y) {
  const [xn, yn] = pixelToNorm(cam, x, y);
  return normalize3([xn, yn, 1]);
}

export function projectPoint(cam, pCam) {
  if (pCam[2] <= 1e-6) return null;
  const xn = pCam[0] / pCam[2];
  const yn = pCam[1] / pCam[2];
  const k1 = cam.k1 || 0;
  const k2 = cam.k2 || 0;
  if (!k1 && !k2) {
    return [cam.cx + cam.f * xn, cam.cy + cam.f * yn];
  }
  const r2 = xn * xn + yn * yn;
  const s = 1 + k1 * r2 + k2 * r2 * r2;
  return [cam.cx + cam.f * xn * s, cam.cy + cam.f * yn * s];
}

export function undistortPixel(cam, x, y) {
  const k1 = cam.k1 || 0;
  const k2 = cam.k2 || 0;
  if (!k1 && !k2) return [x, y];
  const [xn, yn] = pixelToNorm(cam, x, y);
  return [cam.cx + cam.f * xn, cam.cy + cam.f * yn];
}

export function undistortObservation(cam, x, y, ux, uy, du2Px = 0) {
  const xc = x + du2Px * ux;
  const yc = y + du2Px * uy;
  const k1 = cam.k1 || 0;
  const k2 = cam.k2 || 0;
  if (!k1 && !k2) return { x: xc, y: yc, ux, uy };
  const [xu, yu] = undistortPixel(cam, xc, yc);
  const [x2u, y2u] = undistortPixel(cam, xc + 40 * ux, yc + 40 * uy);
  const dx = x2u - xu;
  const dy = y2u - yu;
  const d = Math.hypot(dx, dy);
  return { x: xu, y: yu, ux: d > 1e-9 ? dx / d : ux, uy: d > 1e-9 ? dy / d : uy };
}

// ─── Rolling-Shutter Helpers & Asynchronous Stream Resampling ───────────────

export const DEFAULT_TREAD1_MS = 18.0;
export const DEFAULT_TREAD2_MS = 8.0;
export const MAX_TREAD_MS = 30.0;

export function clampTReadMs(v) {
  return Math.max(-MAX_TREAD_MS, Math.min(MAX_TREAD_MS, Number.isFinite(v) ? v : 0));
}

/** Compensate per-row CMOS rolling-shutter cap exposure timestamp. */
export function rowCapTimestamp(tFrame, y, imgH, tReadMs = 0) {
  if (!tReadMs || !(imgH > 0)) return tFrame;
  return tFrame + tReadMs * (y / imgH - 0.5);
}

/**
 * Compensate intra-frame CMOS rolling-shutter barrel tilt shear from cap pixel velocity (vx, vy) [px/s]:
 *   alpha = (tReadMs / 1000) / H
 *   uTrue = normalize(ux - alpha * uy * vx, uy - alpha * uy * vy)
 */
export function deskewBarrelAxis(ux, uy, vx, vy, imgH, tReadMs = 0) {
  if (!tReadMs || !(imgH > 0) || !Number.isFinite(vx) || !Number.isFinite(vy)) {
    return [ux, uy];
  }
  const cvx = Math.max(-4000, Math.min(4000, vx));
  const cvy = Math.max(-4000, Math.min(4000, vy));
  const alpha = (tReadMs / 1000) / imgH;
  const sx = Math.max(-0.35, Math.min(0.35, alpha * cvx));
  const sy = Math.max(-0.35, Math.min(0.35, alpha * cvy));
  const dx = ux - uy * sx;
  const dy = uy - uy * sy;
  const dm = Math.hypot(dx, dy);
  return dm > 1e-6 ? [dx / dm, dy / dm] : [ux, uy];
}

/**
 * Resample a time-ordered stream `[{ t, x, y, ux, uy, valid, confidence }]` at physical time `tTarget`
 * using 4-point non-uniform Hermite/Catmull-Rom cubic interpolation (handles jittery rVFC dt!).
 * When `rsOpts = { tReadMs, imgH }` has non-zero `tReadMs`, applies per-row cap timestamping and
 * 3-line intra-frame barrel tilt de-skew from Hermite cap velocity.
 */
export function resampleStreamAt(buf, tTarget, maxGapMs = 120, rsOpts = null) {
  const n = buf.length;
  if (n < 2) return null;
  const tReadMs = rsOpts && Number.isFinite(rsOpts.tReadMs) ? rsOpts.tReadMs : 0;
  const imgH = rsOpts && rsOpts.imgH > 0 ? rsOpts.imgH : 720;
  const useRS = Math.abs(tReadMs) > 1e-6;
  const tOf = (s) => (useRS && s.valid ? s.t + tReadMs * (s.y / imgH - 0.5) : s.t);

  const tFirst = tOf(buf[0]);
  const tLast = tOf(buf[n - 1]);
  if (tTarget < tFirst - 1e-3 || tTarget > tLast + 1e-3) return null;

  // Binary search for largest index i with tOf(buf[i]) <= tTarget
  let lo = 0, hi = n - 2;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (tOf(buf[mid]) <= tTarget) {
      if (tOf(buf[mid + 1]) >= tTarget) { lo = mid; break; }
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  let i = Math.max(0, Math.min(n - 2, lo));
  // Guard against tiny local non-monotonicity from invalid/row jumps
  while (i > 0 && tOf(buf[i]) > tTarget) i--;
  while (i < n - 2 && tOf(buf[i + 1]) < tTarget) i++;

  const p1 = buf[i], p2 = buf[i + 1];
  const t1 = tOf(p1), t2 = tOf(p2);

  // Exact-endpoint handling so an adjacent invalid frame doesn't drop a valid sample at tTarget == t1 or t2
  if (p1.valid && Math.abs(tTarget - t1) <= 1e-3) {
    let vx = 0, vy = 0;
    const pPrev = i > 0 && buf[i - 1].valid ? buf[i - 1] : null;
    const pNext = p2.valid ? p2 : null;
    if (pPrev && pNext) {
      const dtS = (tOf(pNext) - tOf(pPrev)) / 1000;
      if (dtS > 1e-4 && dtS <= (2 * maxGapMs) / 1000) {
        vx = (pNext.x - pPrev.x) / dtS;
        vy = (pNext.y - pPrev.y) / dtS;
      }
    } else if (pPrev) {
      const dtS = (t1 - tOf(pPrev)) / 1000;
      if (dtS > 1e-4 && dtS <= maxGapMs / 1000) {
        vx = (p1.x - pPrev.x) / dtS;
        vy = (p1.y - pPrev.y) / dtS;
      }
    } else if (pNext) {
      const dtS = (t2 - t1) / 1000;
      if (dtS > 1e-4 && dtS <= maxGapMs / 1000) {
        vx = (pNext.x - p1.x) / dtS;
        vy = (pNext.y - p1.y) / dtS;
      }
    }
    const [ux, uy] = useRS ? deskewBarrelAxis(p1.ux, p1.uy, vx, vy, imgH, tReadMs) : [p1.ux, p1.uy];
    return { t: tTarget, x: p1.x, y: p1.y, ux, uy, vx, vy, valid: true, confidence: p1.confidence ?? 100 };
  }
  if (p2.valid && Math.abs(tTarget - t2) <= 1e-3) {
    let vx = 0, vy = 0;
    const pPrev = p1.valid ? p1 : null;
    const pNext = i + 2 < n && buf[i + 2].valid ? buf[i + 2] : null;
    if (pPrev && pNext) {
      const dtS = (tOf(pNext) - tOf(pPrev)) / 1000;
      if (dtS > 1e-4 && dtS <= (2 * maxGapMs) / 1000) {
        vx = (pNext.x - pPrev.x) / dtS;
        vy = (pNext.y - pPrev.y) / dtS;
      }
    } else if (pPrev) {
      const dtS = (t2 - t1) / 1000;
      if (dtS > 1e-4 && dtS <= maxGapMs / 1000) {
        vx = (p2.x - pPrev.x) / dtS;
        vy = (p2.y - pPrev.y) / dtS;
      }
    } else if (pNext) {
      const dtS = (tOf(pNext) - t2) / 1000;
      if (dtS > 1e-4 && dtS <= maxGapMs / 1000) {
        vx = (pNext.x - p2.x) / dtS;
        vy = (pNext.y - p2.y) / dtS;
      }
    }
    const [ux, uy] = useRS ? deskewBarrelAxis(p2.ux, p2.uy, vx, vy, imgH, tReadMs) : [p2.ux, p2.uy];
    return { t: tTarget, x: p2.x, y: p2.y, ux, uy, vx, vy, valid: true, confidence: p2.confidence ?? 100 };
  }

  if (!p1.valid || !p2.valid) return null;
  const dt12 = t2 - t1;
  if (dt12 <= 1e-6 || dt12 > maxGapMs) return null;

  const s = Math.max(0, Math.min(1, (tTarget - t1) / dt12));

  // Check if outer stencil points p0 and p3 are valid and contiguous for cubic interpolation
  const p0 = i > 0 ? buf[i - 1] : null;
  const p3 = i + 2 < n ? buf[i + 2] : null;
  const t0 = p0 && p0.valid ? tOf(p0) : 0;
  const t3 = p3 && p3.valid ? tOf(p3) : 0;
  const hasCubic =
    p0 && p0.valid && t1 - t0 > 1e-6 && t1 - t0 <= maxGapMs &&
    p3 && p3.valid && t3 - t2 > 1e-6 && t3 - t2 <= maxGapMs;

  const s2 = s * s, s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1;
  const h10 = s3 - 2 * s2 + s;
  const h01 = -2 * s3 + 3 * s2;
  const h11 = s3 - s2;

  const interpField = (key) => {
    const v1 = p1[key], v2 = p2[key];
    if (!hasCubic) return v1 + (v2 - v1) * s;
    const v0 = p0[key], v3 = p3[key];
    const m1 = ((v2 - v0) / (t2 - t0)) * dt12;
    const m2 = ((v3 - v1) / (t3 - t1)) * dt12;
    return h00 * v1 + h10 * m1 + h01 * v2 + h11 * m2;
  };

  const interpDerivSec = (key) => {
    const v1 = p1[key], v2 = p2[key];
    const dt12Sec = dt12 / 1000;
    if (!hasCubic) return (v2 - v1) / dt12Sec;
    const v0 = p0[key], v3 = p3[key];
    const m1 = ((v2 - v0) / (t2 - t0)) * dt12;
    const m2 = ((v3 - v1) / (t3 - t1)) * dt12;
    const dh00 = 6 * s2 - 6 * s;
    const dh10 = 3 * s2 - 4 * s + 1;
    const dh01 = -6 * s2 + 6 * s;
    const dh11 = 3 * s2 - 2 * s;
    return (dh00 * v1 + dh10 * m1 + dh01 * v2 + dh11 * m2) / dt12Sec;
  };

  const x = interpField('x');
  const y = interpField('y');
  const vx = interpDerivSec('x');
  const vy = interpDerivSec('y');
  let ux = interpField('ux');
  let uy = interpField('uy');
  const um = Math.hypot(ux, uy) || 1;
  ux /= um;
  uy /= um;

  if (useRS) {
    [ux, uy] = deskewBarrelAxis(ux, uy, vx, vy, imgH, tReadMs);
  }

  const confidence = Math.min(p1.confidence ?? 100, p2.confidence ?? 100);
  return { t: tTarget, x, y, ux, uy, vx, vy, valid: true, confidence };
}

/**
 * Compute exact 3x3 Fundamental matrix F mapping Cam 1 pixels -> Cam 2 epipolar lines:
 *   p2^T * F * p1 = 0, where F = K2^{-T} * [t]_x * R * K1^{-1}.
 */
export function computeFundamentalMatrix(calib) {
  if (!calib || !calib.cam1 || !calib.cam2 || !calib.R || !calib.t) return null;
  const { cam1, cam2, R, t } = calib;
  const tx = [
    [0, -t[2], t[1]],
    [t[2], 0, -t[0]],
    [-t[1], t[0], 0],
  ];
  const E = mul3x3(tx, R);
  const K1inv = [
    [1 / cam1.f, 0, -cam1.cx / cam1.f],
    [0, 1 / cam1.f, -cam1.cy / cam1.f],
    [0, 0, 1],
  ];
  const K2invT = [
    [1 / cam2.f, 0, 0],
    [0, 1 / cam2.f, 0],
    [-cam2.cx / cam2.f, -cam2.cy / cam2.f, 1],
  ];
  return mul3x3(K2invT, mul3x3(E, K1inv));
}

// ─── Core 3D Triangulation Primitives ───────────────────────────────────────

/**
 * Closest-approach midpoint triangulation between Cam 1 (origin O1 = 0) and Cam 2 (O2 = -R^T t).
 * Returns `{ T, P1, P2, dMiss, lam1, lam2, valid }`.
 */
export function triangulateCapRays(cam1, cam2, R, t, x1, y1, x2, y2, du2Px = 0, ux2 = 0, uy2 = 1) {
  const x2c = x2 + du2Px * ux2;
  const y2c = y2 + du2Px * uy2;
  const v1 = pixelToRay(cam1, x1, y1);
  const r2 = pixelToRay(cam2, x2c, y2c);
  const v2 = mul3x3TVec(R, r2);
  const O2 = scale3(mul3x3TVec(R, t), -1);

  const b = dot3(v1, v2);
  const denom = 1 - b * b;
  if (denom < 1e-6) return { valid: false, dMiss: Infinity };

  const d1 = dot3(v1, O2);
  const d2 = dot3(v2, O2);
  const lam1 = (d1 - b * d2) / denom;
  const lam2 = (b * d1 - d2) / denom;
  if (lam1 <= 1e-4 || lam2 <= 1e-4) return { valid: false, dMiss: Infinity };

  const P1 = scale3(v1, lam1);
  const P2 = add3(O2, scale3(v2, lam2));
  const T = scale3(add3(P1, P2), 0.5);
  const dMiss = dist3(P1, P2);
  return { T, P1, P2, dMiss, lam1, lam2, v1, v2, O2, valid: true };
}

/**
 * Barrel-plane intersection giving exact 3D unit barrel direction pointing DOWN toward the nib!
 * Zero longitudinal aperture error (never assumes q1 and q2 are the same physical 3D point).
 */
export function intersectBarrelPlanes(cam1, cam2, R, x1, y1, ux1, uy1, x2, y2, ux2, uy2, du2Px = 0) {
  const stepPx = 40;
  const v1 = pixelToRay(cam1, x1, y1);
  const q1 = pixelToRay(cam1, x1 + stepPx * ux1, y1 + stepPx * uy1);
  const n1Raw = cross3(v1, q1);
  if (norm3(n1Raw) < 1e-8) return null;
  const n1 = normalize3(n1Raw);

  const x2c = x2 + du2Px * ux2;
  const y2c = y2 + du2Px * uy2;
  const v2 = mul3x3TVec(R, pixelToRay(cam2, x2c, y2c));
  const q2 = mul3x3TVec(R, pixelToRay(cam2, x2c + stepPx * ux2, y2c + stepPx * uy2));
  const n2Raw = cross3(v2, q2);
  if (norm3(n2Raw) < 1e-8) return null;
  const n2 = normalize3(n2Raw);

  const dRaw = cross3(n1, n2);
  const sinAngle = norm3(dRaw);
  if (sinAngle < 0.08) return null; // Nearly coplanar barrel planes
  let d = scale3(dRaw, 1 / sinAngle);

  // Exact sign disambiguation: barrel must point along Cam 1's downward shaft ray (q1 - v1)
  if (dot3(d, sub3(q1, v1)) < 0) d = scale3(d, -1);
  return { d, sinAngle, n1, n2 };
}

// ─── Essential Matrix (Hartley-Normalized 8-Point + RANSAC + LM BA) ─────────

function hartleyNormalize(pts) {
  const n = pts.length;
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += pts[i][0]; my += pts[i][1]; }
  mx /= n; my /= n;
  let meanDist = 0;
  for (let i = 0; i < n; i++) meanDist += Math.hypot(pts[i][0] - mx, pts[i][1] - my);
  meanDist /= n;
  const s = meanDist > 1e-9 ? Math.SQRT2 / meanDist : 1;
  const norm = pts.map(([x, y]) => [(x - mx) * s, (y - my) * s]);
  const T = [
    [s, 0, -s * mx],
    [0, s, -s * my],
    [0, 0, 1],
  ];
  return { norm, T };
}

/** Fit rank-2 Essential matrix E from >=8 normalized camera pairs (with optional per-point weights). */
function fitEssential8Point(n1Pts, n2Pts, weights = null) {
  const m = n1Pts.length;
  if (m < 8) return null;
  const h1 = hartleyNormalize(n1Pts);
  const h2 = hartleyNormalize(n2Pts);

  // Build 9x9 normal matrix A^T W A directly (zero large matrix allocation!)
  const AtA = Array.from({ length: 9 }, () => new Float64Array(9));
  const row = new Float64Array(9);
  for (let i = 0; i < m; i++) {
    const [x1, y1] = h1.norm[i];
    const [x2, y2] = h2.norm[i];
    const w = weights ? weights[i] : 1;
    row[0] = x2 * x1; row[1] = x2 * y1; row[2] = x2;
    row[3] = y2 * x1; row[4] = y2 * y1; row[5] = y2;
    row[6] = x1;      row[7] = y1;      row[8] = 1;
    for (let r = 0; r < 9; r++) {
      const wr = w * row[r];
      for (let c = r; c < 9; c++) AtA[r][c] += wr * row[c];
    }
  }
  for (let r = 0; r < 9; r++) for (let c = 0; c < r; c++) AtA[r][c] = AtA[c][r];

  const { vectors } = jacobiEigenSymmetric(AtA, 50);
  const eVec = vectors[8]; // smallest singular vector
  const Ehat = [
    [eVec[0], eVec[1], eVec[2]],
    [eVec[3], eVec[4], eVec[5]],
    [eVec[6], eVec[7], eVec[8]],
  ];
  // Un-normalize: E_raw = T2^T * Ehat * T1
  const Eraw = mul3x3(transpose3(h2.T), mul3x3(Ehat, h1.T));
  // Enforce Essential matrix constraint: singular values = (1, 1, 0)
  const { U, V } = svd3x3(Eraw);
  const Vt = transpose3(V);
  const diag110 = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 0],
  ];
  return mul3x3(U, mul3x3(diag110, Vt));
}

/** Sampson epipolar error in pixels for normalized points (n1, n2) under Essential matrix E. */
function sampsonErrorPx(E, n1, n2, fAvg) {
  const x1 = [n1[0], n1[1], 1];
  const x2 = [n2[0], n2[1], 1];
  const Ex1 = mul3x3Vec(E, x1);
  const Etx2 = mul3x3TVec(E, x2);
  const num = dot3(x2, Ex1);
  const den = Ex1[0] * Ex1[0] + Ex1[1] * Ex1[1] + Etx2[0] * Etx2[0] + Etx2[1] * Etx2[1];
  if (den < 1e-16) return 1e6;
  return (Math.abs(num) / Math.sqrt(den)) * fAvg;
}

/** Decompose Essential matrix E into the 4 candidate (R, t) pairs with det(R) = +1 and ||t|| = 1. */
function decomposeEssential(E) {
  let { U, V } = svd3x3(E);
  if (det3(U) < 0) U = U.map((r) => [r[0], r[1], -r[2]]);
  if (det3(V) < 0) V = V.map((r) => [r[0], r[1], -r[2]]);
  const Vt = transpose3(V);
  const W = [
    [0, -1, 0],
    [1, 0, 0],
    [0, 0, 1],
  ];
  const Wt = transpose3(W);
  const R1 = mul3x3(U, mul3x3(W, Vt));
  const R2 = mul3x3(U, mul3x3(Wt, Vt));
  const tPos = normalize3([U[0][2], U[1][2], U[2][2]]);
  const tNeg = scale3(tPos, -1);
  return [
    { R: R1, t: tPos },
    { R: R1, t: tNeg },
    { R: R2, t: tPos },
    { R: R2, t: tNeg },
  ];
}

/** Pick unique cheirality-consistent (R, t) maximizing positive depths in both cameras. */
function selectCheiralPose(E, pairs, cam1, cam2) {
  const cands = decomposeEssential(E);
  let best = null;
  let bestScore = -1;
  for (const cand of cands) {
    let frontCount = 0;
    let missSum = 0;
    for (const p of pairs) {
      const tri = triangulateCapRays(cam1, cam2, cand.R, cand.t, p.x1, p.y1, p.x2, p.y2, 0, p.ux2, p.uy2);
      if (!tri.valid) continue;
      const p2Cam = add3(mul3x3Vec(cand.R, tri.T), cand.t);
      if (tri.T[2] > 0.05 && p2Cam[2] > 0.05) {
        frontCount++;
        missSum += tri.dMiss;
      }
    }
    const score = frontCount - 0.01 * missSum;
    if (score > bestScore) {
      bestScore = score;
      best = { ...cand, frontCount };
    }
  }
  return best;
}

/** Build an orthonormal tangent basis (e1, e2) perpendicular to unit vector tHat. */
function tangentBasis(tHat) {
  const ref = Math.abs(tHat[0]) < 0.85 ? [1, 0, 0] : [0, 1, 0];
  const e1 = normalize3(cross3(tHat, ref));
  const e2 = normalize3(cross3(tHat, e1));
  return [e1, e2];
}

// ─── StereoCalibrator (12-Second Zero-Checkerboard 3-Step Wizard) ───────────

export class StereoCalibrator {
  constructor({
    cam1 = makeIntrinsics(1280, 720, 0.785),
    cam2 = makeIntrinsics(1280, 720, 0.701),
    penLengthMm = 140,
    tRead1Ms = DEFAULT_TREAD1_MS,
    tRead2Ms = DEFAULT_TREAD2_MS,
  } = {}) {
    this.cam1 = normalizeCamIntrinsics(cam1);
    this.cam2 = normalizeCamIntrinsics(cam2);
    this.penLengthMm = penLengthMm;
    this.defaultTRead1Ms = clampTReadMs(tRead1Ms);
    this.defaultTRead2Ms = clampTReadMs(tRead2Ms);
    this.extrinsics = null; // { R, t, dt0Ms, du2Px, tRead1Ms, tRead2Ms, azimuthDeg, reprojPx, inlierRatio, volumeRatio }
    this.penScale = null;   // { Lu, scaleMm, pivotRmsMm, swingStdDeg }
    this.plane = null;      // { p0, ex, ey, np, sigmaZMm, zThreshMm }
  }

  /**
   * Build synchronized frame pairs from stream1 and stream2 given candidate dt0Ms (`t1 = t2 - dt0Ms`).
   * Optional `rsOpts = { cam1, cam2, tRead1Ms, tRead2Ms }` enables per-row cap timestamping and
   * intra-frame barrel tilt de-skew on both cameras.
   */
  static buildSyncPairs(stream1, stream2, dt0Ms, maxPairs = 260, rsOpts = null) {
    const valid2Idx = [];
    for (let i = 0; i < stream2.length; i++) if (stream2[i].valid) valid2Idx.push(i);
    if (valid2Idx.length < 16 || stream1.length < 16) return [];
    const stride = Math.max(1, Math.floor(valid2Idx.length / maxPairs));
    const tr1 = rsOpts?.tRead1Ms || 0;
    const tr2 = rsOpts?.tRead2Ms || 0;
    const h1 = rsOpts?.cam1?.h || 720;
    const h2 = rsOpts?.cam2?.h || 720;
    const rs1 = Math.abs(tr1) > 1e-6 ? { tReadMs: tr1, imgH: h1 } : null;
    const rs2 = Math.abs(tr2) > 1e-6 ? { tReadMs: tr2, imgH: h2 } : null;

    const pairs = [];
    for (let k = 0; k < valid2Idx.length; k += stride) {
      const s2raw = stream2[valid2Idx[k]];
      const tCap2 = rs2 ? rowCapTimestamp(s2raw.t, s2raw.y, h2, tr2) : s2raw.t;
      const s2 = rs2 ? (resampleStreamAt(stream2, tCap2, 120, rs2) || s2raw) : s2raw;
      const s1 = resampleStreamAt(stream1, tCap2 - dt0Ms, 120, rs1);
      if (!s1) continue;
      pairs.push({
        t: tCap2,
        x1: s1.x, y1: s1.y, ux1: s1.ux, uy1: s1.uy,
        x2: s2.x, y2: s2.y, ux2: s2.ux, uy2: s2.uy,
      });
    }
    return pairs;
  }

  /**
   * How far apart the two cameras' sight lines pass at the pen top in a later step, in px (median), using the wave's solution.
   * 1 to 5 px when both trackers still sit where they sat in the wave; it grows with every px that one of them has slid.
   */
  checkAgreementPx(stream1, stream2) {
    if (!this.extrinsics) return null;
    const { R, t, dt0Ms, du2Px, tRead1Ms = 0, tRead2Ms = 0 } = this.extrinsics;
    const pairs = StereoCalibrator.buildSyncPairs(stream1, stream2, dt0Ms, 200, { cam1: this.cam1, cam2: this.cam2, tRead1Ms, tRead2Ms });
    const normScale = this.cam1.w > 0 ? 1280 / this.cam1.w : 1;
    const miss = [];
    for (const p of pairs) {
      const tri = triangulateCapRays(this.cam1, this.cam2, R, t, p.x1, p.y1, p.x2, p.y2, du2Px, p.ux2, p.uy2);
      if (tri.valid) miss.push(((tri.dMiss * this.cam1.f) / Math.max(1e-6, tri.T[2])) * normScale);
    }
    return miss.length >= 10 ? medianSorted(miss) : null;
  }

  /** Robust IRLS 8-point Sampson median error for one candidate dt0Ms. */
  _evalTimeOffset(stream1, stream2, dt0Ms) {
    const pairs = StereoCalibrator.buildSyncPairs(stream1, stream2, dt0Ms, 140);
    if (pairs.length < 16) return { medErr: 1e6, pairs: [] };
    const n1 = pairs.map((p) => pixelToNorm(this.cam1, p.x1, p.y1));
    const n2 = pairs.map((p) => pixelToNorm(this.cam2, p.x2, p.y2));
    const fAvg = 0.5 * (this.cam1.f + this.cam2.f);

    let weights = new Float64Array(pairs.length).fill(1);
    let E = null;
    for (let pass = 0; pass < 3; pass++) {
      E = fitEssential8Point(n1, n2, weights);
      if (!E) return { medErr: 1e6, pairs };
      const errs = pairs.map((_, k) => sampsonErrorPx(E, n1[k], n2[k], fAvg));
      const med = Math.max(0.5, medianSorted(errs));
      for (let k = 0; k < pairs.length; k++) {
        const r = errs[k] / (2.0 * med);
        weights[k] = 1 / (1 + r * r);
      }
    }
    const errs = pairs.map((_, k) => sampsonErrorPx(E, n1[k], n2[k], fAvg));
    return { medErr: medianSorted(errs), pairs };
  }

  /**
   * Step 1 — 3D Pen Wave Calibration (~10s, strictly above both blindfold horizons).
   * Solves timestamp lag dt0Ms, (R, t_hat), and Cam-2 click-height offset du2Px via
   * dt0 grid sweep + Hartley 8-point RANSAC + 7-DOF Levenberg-Marquardt bundle adjustment.
   */
  solveExtrinsicsFromWave(stream1, stream2, { dtRangeMs = 120, ransacIters = 500, inlierThreshPx = 6.0, seed = 1337 } = {}) {
    if (stream1.length < 24 || stream2.length < 24) {
      throw new Error('Need at least ~2 seconds of synced 3D pen wave motion on both cameras.');
    }

    // 1. Coarse 4 ms sweep across [-dtRangeMs, +dtRangeMs]
    let bestDt = 0, bestErr = Infinity;
    for (let dt = -dtRangeMs; dt <= dtRangeMs; dt += 4) {
      const { medErr } = this._evalTimeOffset(stream1, stream2, dt);
      if (medErr < bestErr) { bestErr = medErr; bestDt = dt; }
    }
    // 2. Fine 1 ms sweep around coarse winner + parabolic sub-ms refinement
    const fineScores = [];
    let fineBestIdx = 0;
    for (let dt = bestDt - 6; dt <= bestDt + 6; dt += 1) {
      const { medErr } = this._evalTimeOffset(stream1, stream2, dt);
      fineScores.push({ dt, medErr });
      if (medErr < fineScores[fineBestIdx].medErr) fineBestIdx = fineScores.length - 1;
    }
    let dt0Ms = fineScores[fineBestIdx].dt;
    if (fineBestIdx > 0 && fineBestIdx < fineScores.length - 1) {
      const y0 = fineScores[fineBestIdx - 1].medErr;
      const y1 = fineScores[fineBestIdx].medErr;
      const y2 = fineScores[fineBestIdx + 1].medErr;
      const denom = y0 - 2 * y1 + y2;
      if (denom > 1e-9) dt0Ms += Math.max(-0.5, Math.min(0.5, 0.5 * (y0 - y2) / denom));
    }

    // 3. Synchronized pairs at dt0Ms -> Hartley 8-point RANSAC
    const pairs = StereoCalibrator.buildSyncPairs(stream1, stream2, dt0Ms, 260);
    if (pairs.length < 16) throw new Error('Not enough overlapping frames between the two cameras.');
    const n1 = pairs.map((p) => pixelToNorm(this.cam1, p.x1, p.y1));
    const n2 = pairs.map((p) => pixelToNorm(this.cam2, p.x2, p.y2));
    const fAvg = 0.5 * (this.cam1.f + this.cam2.f);

    // Deterministic PRNG for reproducible RANSAC
    let rngState = seed >>> 0;
    const randInt = (max) => {
      rngState = (Math.imul(1664525, rngState) + 1013904223) >>> 0;
      return rngState % max;
    };

    let bestInliers = [];
    let bestInlierScore = -1;
    const N = pairs.length;
    const idx8 = new Int32Array(8);

    for (let iter = 0; iter < ransacIters; iter++) {
      let k = 0;
      while (k < 8) {
        const cand = randInt(N);
        let dup = false;
        for (let j = 0; j < k; j++) if (idx8[j] === cand) { dup = true; break; }
        if (!dup) idx8[k++] = cand;
      }
      const s1 = [], s2 = [];
      for (let j = 0; j < 8; j++) { s1.push(n1[idx8[j]]); s2.push(n2[idx8[j]]); }
      const E = fitEssential8Point(s1, s2);
      if (!E) continue;

      const inl = [];
      let score = 0;
      for (let i = 0; i < N; i++) {
        const err = sampsonErrorPx(E, n1[i], n2[i], fAvg);
        if (err <= inlierThreshPx) {
          inl.push(i);
          score += 1 - (err * err) / (inlierThreshPx * inlierThreshPx);
        }
      }
      if (score > bestInlierScore) {
        bestInlierScore = score;
        bestInliers = inl;
      }
    }

    if (bestInliers.length < 12) {
      throw new Error('Stereo wave failed RANSAC consensus — ensure both cameras lock onto the same pen top and move in 3D.');
    }

    // Refit E via 3 IRLS passes starting from RANSAC inliers so all valid points anchor the initial pose
    let wRefit = new Float64Array(N);
    for (const idx of bestInliers) wRefit[idx] = 1;
    let Erefit = fitEssential8Point(n1, n2, wRefit);
    for (let pass = 0; pass < 3 && Erefit; pass++) {
      const errs = pairs.map((_, k) => sampsonErrorPx(Erefit, n1[k], n2[k], fAvg));
      const med = Math.max(0.8, medianSorted(errs));
      for (let k = 0; k < N; k++) {
        const r = errs[k] / (2.5 * med);
        wRefit[k] = 1 / (1 + r * r);
      }
      Erefit = fitEssential8Point(n1, n2, wRefit) || Erefit;
    }
    const inlierPairs = bestInliers.map((i) => pairs[i]);
    const pose = selectCheiralPose(Erefit, inlierPairs, this.cam1, this.cam2);
    if (!pose || pose.frontCount < 10) {
      throw new Error('Could not resolve positive-depth stereo pose — wave the pen in front of both lenses.');
    }

    // 4. Joint 7-DOF -> 9-DOF Levenberg-Marquardt BA optimizing
    //    [wx, wy, wz, phi_t, psi_t, du2Px, dt0Ms, tRead1Ms, tRead2Ms]
    //    over symmetric 2D reprojection residuals of triangulated 3D cap points!
    const valid1Times = [];
    for (let i = 0; i < stream1.length; i++) if (stream1[i].valid) valid1Times.push(stream1[i].t);
    if (valid1Times.length < 16) {
      throw new Error('Not enough valid Cam 1 frames during 3D pen wave.');
    }
    const valid2WithIdx = [];
    for (let i = 0; i < stream2.length; i++) if (stream2[i].valid) valid2WithIdx.push(i);
    const t1Min = valid1Times[Math.min(2, valid1Times.length - 1)] + 42;
    const t1Max = valid1Times[Math.max(0, valid1Times.length - 3)] - 42;
    const interior2Idx = valid2WithIdx.filter((idx) => {
      const t2 = stream2[idx].t;
      return t2 - dt0Ms >= t1Min && t2 - dt0Ms <= t1Max;
    });
    const useInterior = interior2Idx.length >= 20 ? interior2Idx : valid2WithIdx.filter((idx) => {
      const t2 = stream2[idx].t;
      return t2 - dt0Ms >= valid1Times[0] + 15 && t2 - dt0Ms <= valid1Times[valid1Times.length - 1] - 15;
    });
    const baStride = Math.max(1, Math.floor(useInterior.length / 220));
    const baSamples2 = [];
    for (let k = 0; k < useInterior.length; k += baStride) {
      const idx = useInterior[k];
      const s2 = stream2[idx];
      // Precompute Cam 2 cap pixel velocity (px/s) for intra-frame barrel de-skew during BA
      let vx2 = 0, vy2 = 0;
      const pPrev = idx > 0 && stream2[idx - 1].valid ? stream2[idx - 1] : null;
      const pNext = idx + 1 < stream2.length && stream2[idx + 1].valid ? stream2[idx + 1] : null;
      if (pPrev && pNext && pNext.t - pPrev.t > 1e-3) {
        const dtS = (pNext.t - pPrev.t) / 1000;
        vx2 = (pNext.x - pPrev.x) / dtS;
        vy2 = (pNext.y - pPrev.y) / dtS;
      }
      baSamples2.push({ ...s2, vx2, vy2 });
    }

    const sumSq = (arr, limit = arr.length) => {
      let s = 0;
      for (let i = 0; i < limit; i++) s += arr[i] * arr[i];
      return s;
    };

    const runBA = (init, { solveRS = false, fixNuisance = false, prior1 = 0, prior2 = 0, priorW = 0.04, maxIters = 20 } = {}) => {
      let Rcur = init.R;
      let tcur = normalize3(init.t);
      let duCur = init.du2Px;
      let dtCur = init.dt0Ms;
      let tr1Cur = solveRS ? clampTReadMs(init.tRead1Ms) : 0;
      let tr2Cur = solveRS ? clampTReadMs(init.tRead2Ms) : 0;
      const nParams = fixNuisance ? 5 : solveRS ? 9 : 7;
      const nData = baSamples2.length * 4;
      const nRes = nData + (solveRS ? 3 : 1);
      const eps = fixNuisance
        ? [1e-4, 1e-4, 1e-4, 1e-4, 1e-4]
        : solveRS
          ? [1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 0.05, 0.05, 0.25, 0.25]
          : [1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 0.05, 0.05];

      const evalRes = (Rmat, tVec, du2, dt, tr1, tr2) => {
        const res = new Float64Array(nRes);
        const huberDelta = 3.5;
        const missComp = huberDelta * 0.5; // constant Huber-capped penalty for dropped Cam 1 frames (never aborts BA!)
        const rs1 = Math.abs(tr1) > 1e-6 ? { tReadMs: tr1, imgH: this.cam1.h } : null;
        let validCount = 0;
        for (let i = 0; i < baSamples2.length; i++) {
          const s2 = baSamples2[i];
          const tCap2 = Math.abs(tr2) > 1e-6 ? rowCapTimestamp(s2.t, s2.y, this.cam2.h, tr2) : s2.t;
          const s1 = resampleStreamAt(stream1, tCap2 - dt, 120, rs1);
          if (!s1) {
            const b = i * 4;
            res[b] = res[b + 1] = res[b + 2] = res[b + 3] = missComp;
            continue;
          }
          const [ux2d, uy2d] = Math.abs(tr2) > 1e-6
            ? deskewBarrelAxis(s2.ux, s2.uy, s2.vx2, s2.vy2, this.cam2.h, tr2)
            : [s2.ux, s2.uy];
          const tri = triangulateCapRays(this.cam1, this.cam2, Rmat, tVec, s1.x, s1.y, s2.x, s2.y, du2, ux2d, uy2d);
          if (!tri.valid || tri.T[2] <= 0.05) {
            const b = i * 4;
            res[b] = res[b + 1] = res[b + 2] = res[b + 3] = 50.0;
            continue;
          }
          const p1Hat = projectPoint(this.cam1, tri.T);
          const p2Cam = add3(mul3x3Vec(Rmat, tri.T), tVec);
          const p2Hat = p2Cam[2] > 0.05 ? projectPoint(this.cam2, p2Cam) : null;
          if (!p1Hat || !p2Hat) {
            const b = i * 4;
            res[b] = res[b + 1] = res[b + 2] = res[b + 3] = 50.0;
            continue;
          }
          const x2c = s2.x + du2 * ux2d;
          const y2c = s2.y + du2 * uy2d;
          const r0 = p1Hat[0] - s1.x;
          const r1 = p1Hat[1] - s1.y;
          const r2 = p2Hat[0] - x2c;
          const r3 = p2Hat[1] - y2c;
          const mag = Math.hypot(r0, r1, r2, r3);
          const w = mag > huberDelta ? Math.sqrt(huberDelta / mag) : 1.0;
          const b = i * 4;
          res[b] = r0 * w;
          res[b + 1] = r1 * w;
          res[b + 2] = r2 * w;
          res[b + 3] = r3 * w;
          validCount++;
        }
        // Physically grounded zero-mean ridge prior on du2Px (click-height mismatch ~0-10 px)
        // prevents gauge trade-off against camera translation/RS without over-shrinking real offsets.
        res[nData] = 0.095 * du2;
        if (solveRS) {
          res[nData + 1] = priorW * (tr1 - prior1);
          res[nData + 2] = priorW * (tr2 - prior2);
        }
        return validCount >= Math.max(12, Math.floor(baSamples2.length * 0.70)) ? { res, validCount } : null;
      };

      let lambda = 1e-2;
      let lastEval = evalRes(Rcur, tcur, duCur, dtCur, tr1Cur, tr2Cur);
      for (let it = 0; it < maxIters && lastEval; it++) {
        const r0 = lastEval.res;
        const cost0 = sumSq(r0);
        const [et1, et2] = tangentBasis(tcur);

        const applyDelta = (d) => {
          const Rn = mul3x3(rodrigues([d[0], d[1], d[2]]), Rcur);
          const tn = normalize3(add3(tcur, add3(scale3(et1, d[3]), scale3(et2, d[4]))));
          const dDu = fixNuisance ? 0 : Math.max(-4.0, Math.min(4.0, d[5]));
          const dDt = fixNuisance ? 0 : Math.max(-5.0, Math.min(5.0, d[6]));
          const du = Math.max(-22, Math.min(22, duCur + dDu));
          const dt = Math.max(-dtRangeMs, Math.min(dtRangeMs, dtCur + dDt));
          const dTr1 = solveRS ? Math.max(-5.0, Math.min(5.0, d[7])) : 0;
          const dTr2 = solveRS ? Math.max(-5.0, Math.min(5.0, d[8])) : 0;
          const tr1 = solveRS ? clampTReadMs(tr1Cur + dTr1) : 0;
          const tr2 = solveRS ? clampTReadMs(tr2Cur + dTr2) : 0;
          return { Rn, tn, du, dt, tr1, tr2 };
        };

        const J = Array.from({ length: nParams }, () => new Float64Array(nRes));
        for (let p = 0; p < nParams; p++) {
          let step = eps[p];
          if (p === 5 && duCur + step > 22) step = -eps[p];
          else if (p === 6 && dtCur + step > dtRangeMs) step = -eps[p];
          else if (p === 7 && tr1Cur + step > MAX_TREAD_MS) step = -eps[p];
          else if (p === 8 && tr2Cur + step > MAX_TREAD_MS) step = -eps[p];
          const dp = new Float64Array(nParams);
          dp[p] = step;
          let cand = applyDelta(dp);
          let evp = evalRes(cand.Rn, cand.tn, cand.du, cand.dt, cand.tr1, cand.tr2);
          if (!evp) {
            step = -step;
            dp[p] = step;
            cand = applyDelta(dp);
            evp = evalRes(cand.Rn, cand.tn, cand.du, cand.dt, cand.tr1, cand.tr2);
            if (!evp) continue;
          }
          const invE = 1 / step;
          for (let k = 0; k < nRes; k++) J[p][k] = (evp.res[k] - r0[k]) * invE;
        }

        const JtJ = Array.from({ length: nParams }, () => new Float64Array(nParams));
        const Jtr = new Float64Array(nParams);
        for (let a = 0; a < nParams; a++) {
          for (let k = 0; k < nRes; k++) Jtr[a] += J[a][k] * r0[k];
          for (let b = a; b < nParams; b++) {
            let s = 0;
            for (let k = 0; k < nRes; k++) s += J[a][k] * J[b][k];
            JtJ[a][b] = JtJ[b][a] = s;
          }
        }

        let accepted = false;
        for (let tries = 0; tries < 5; tries++) {
          const A = JtJ.map((row, i) => {
            const out = Float64Array.from(row);
            out[i] += lambda * Math.max(1e-4, row[i]);
            return out;
          });
          const negG = Float64Array.from(Jtr, (v) => -v);
          const delta = solveLinear(A, negG);
          if (!delta) { lambda *= 10; continue; }

          const cand = applyDelta(delta);
          const ev1 = evalRes(cand.Rn, cand.tn, cand.du, cand.dt, cand.tr1, cand.tr2);
          const cost1 = ev1 ? sumSq(ev1.res) : Infinity;
          if (cost1 < cost0) {
            Rcur = cand.Rn; tcur = cand.tn; duCur = cand.du; dtCur = cand.dt;
            tr1Cur = cand.tr1; tr2Cur = cand.tr2;
            lastEval = ev1;
            lambda = Math.max(1e-5, lambda * 0.35);
            accepted = true;
            let stepSq = 0;
            for (let p = 0; p < nParams; p++) stepSq += delta[p] * delta[p];
            if (Math.sqrt(stepSq) < 1e-4) it = 999;
            break;
          }
          lambda = Math.min(1e6, lambda * 5);
        }
        if (!accepted) break;
      }

      const dataCost = lastEval ? sumSq(lastEval.res, nData) : Infinity;
      const totalCost = lastEval ? sumSq(lastEval.res) : Infinity;
      const validCount = lastEval ? lastEval.validCount : 0;
      return { R: Rcur, t: tcur, du2Px: duCur, dt0Ms: dtCur, tRead1Ms: tr1Cur, tRead2Ms: tr2Cur, dataCost, totalCost, validCount };
    };

    // Stage 1: 5-DOF Pose Lock (R, t only) to eliminate coarse 8-point residual before releasing du2/dt0!
    const fit5 = runBA(
      { R: pose.R, t: normalize3(pose.t), du2Px: 0, dt0Ms, tRead1Ms: 0, tRead2Ms: 0 },
      { fixNuisance: true, solveRS: false, maxIters: 20 }
    );
    // Stage 2: 7-DOF Joint BA (R, t, du2Px, dt0Ms) from Stage 1's clean pose lock
    const fit7 = runBA(fit5, { solveRS: false, maxIters: 35 });
    if (!Number.isFinite(fit7.dataCost) || fit7.validCount < 12) {
      throw new Error('The two pictures do not fit together: the tracking slid along the pen or left it. Click the pen top again in both pictures (a strip of tape just below the top helps), then wave again.');
    }

    // Stage 3: 9-DOF RS probe (weak zero-centered ridge) to test whether wave contains genuine RS signal!
    const fit9Free = runBA(fit7, { solveRS: true, prior1: 0, prior2: 0, priorW: 0.04, maxIters: 24 });
    const sigma2 = Math.max(0.08, fit9Free.dataCost / Math.max(1, fit9Free.validCount - 9));
    const rsFStat = ((fit7.dataCost - fit9Free.dataCost) * 0.5) / sigma2;

    let bestFit = fit7;
    if (rsFStat >= 8.5 && Number.isFinite(fit9Free.dataCost)) {
      // Clear RS signal detected! Solve 9-DOF with gentle regularization toward hardware priors (18, 8) ms
      const fit9PriorFromDef = runBA(
        { ...fit7, tRead1Ms: this.defaultTRead1Ms, tRead2Ms: this.defaultTRead2Ms },
        { solveRS: true, prior1: this.defaultTRead1Ms, prior2: this.defaultTRead2Ms, priorW: 0.18, maxIters: 30 }
      );
      const fit9PriorFromFree = runBA(
        fit9Free,
        { solveRS: true, prior1: this.defaultTRead1Ms, prior2: this.defaultTRead2Ms, priorW: 0.18, maxIters: 24 }
      );
      bestFit = fit9PriorFromDef.totalCost <= fit9PriorFromFree.totalCost ? fit9PriorFromDef : fit9PriorFromFree;
    }

    const R = bestFit.R;
    const t = bestFit.t;
    const du2Px = bestFit.du2Px;
    const curDt = bestFit.dt0Ms;
    const tRead1Ms = clampTReadMs(bestFit.tRead1Ms);
    const tRead2Ms = clampTReadMs(bestFit.tRead2Ms);

    // 5. Final diagnostics: triangulated volume ratio, azimuth angle, RMS reprojection px
    const finalPairs = StereoCalibrator.buildSyncPairs(stream1, stream2, curDt, 300, {
      cam1: this.cam1, cam2: this.cam2, tRead1Ms, tRead2Ms,
    });
    const pts3d = [];
    const reprojErrs = [];
    for (const p of finalPairs) {
      const tri = triangulateCapRays(this.cam1, this.cam2, R, t, p.x1, p.y1, p.x2, p.y2, du2Px, p.ux2, p.uy2);
      if (!tri.valid) continue;
      const p1Hat = projectPoint(this.cam1, tri.T);
      const p2Hat = projectPoint(this.cam2, add3(mul3x3Vec(R, tri.T), t));
      if (!p1Hat || !p2Hat) continue;
      const err1 = Math.hypot(p1Hat[0] - p.x1, p1Hat[1] - p.y1);
      const err2 = Math.hypot(p2Hat[0] - (p.x2 + du2Px * p.ux2), p2Hat[1] - (p.y2 + du2Px * p.uy2));
      const err = 0.5 * (err1 + err2);
      if (err < 8.0) {
        pts3d.push(tri.T);
        reprojErrs.push(err);
      }
    }
    if (pts3d.length < Math.max(12, Math.floor(finalPairs.length * 0.25))) {
      throw new Error('Too few triangulated 3D wave points after bundle adjustment.');
    }

    // Volume non-degeneracy check: sigma_3 / sigma_1 of 3D wave cloud
    const meanT = [0, 0, 0];
    for (const p of pts3d) { meanT[0] += p[0]; meanT[1] += p[1]; meanT[2] += p[2]; }
    meanT[0] /= pts3d.length; meanT[1] /= pts3d.length; meanT[2] /= pts3d.length;
    const cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const p of pts3d) {
      const d = sub3(p, meanT);
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) cov[a][b] += d[a] * d[b];
    }
    const eig = jacobiEigenSymmetric(cov, 40);
    const s1 = Math.sqrt(Math.max(0, eig.values[0]));
    const s3 = Math.sqrt(Math.max(0, eig.values[2]));
    const volumeRatio = s1 > 1e-9 ? s3 / s1 : 0;
    if (volumeRatio < 0.08) {
      throw new Error('3D wave was too flat — wave left/right, up/down, AND toward/away from the cameras.');
    }

    // Azimuth separation angle between viewing rays from O1 and O2 to wave centroid
    const O2 = scale3(mul3x3TVec(R, t), -1);
    const view1 = normalize3(meanT);
    const view2 = normalize3(sub3(meanT, O2));
    const azimuthDeg = Math.acos(Math.max(-1, Math.min(1, dot3(view1, view2)))) / DEG;
    const reprojPx = Math.sqrt(reprojErrs.reduce((s, e) => s + e * e, 0) / reprojErrs.length);
    if (!Number.isFinite(reprojPx) || reprojPx > 3.0) {
      throw new Error(`Wave reprojection residual too high (${reprojPx.toFixed(2)} px) — keep both lenses locked on the pen cap and re-wave.`);
    }

    this.extrinsics = {
      R,
      t,
      dt0Ms: curDt,
      du2Px,
      tRead1Ms,
      tRead2Ms,
      azimuthDeg,
      reprojPx,
      inlierRatio: bestInliers.length / pairs.length,
      volumeRatio,
    };
    this._steps = { wave: [stream1, stream2] };
    return this.extrinsics;
  }

  /**
   * Step 2 — Nib-Pinned Pivot (~2s, nib stationary on hidden paper while swirling pen top).
   * Closed-form least-squares pen length Lu in stereo baseline units -> metric mm scale!
   */
  solvePenLengthFromPivot(stream1, stream2, penLengthMm = this.penLengthMm) {
    if (!this.extrinsics) throw new Error('Complete Step 1 (3D Pen Wave) before pivot calibration.');
    const { R, t, dt0Ms, du2Px, tRead1Ms = 0, tRead2Ms = 0 } = this.extrinsics;
    const pairs = StereoCalibrator.buildSyncPairs(stream1, stream2, dt0Ms, 400, {
      cam1: this.cam1, cam2: this.cam2, tRead1Ms, tRead2Ms,
    });

    const Ts = [], Ds = [];
    for (const p of pairs) {
      const tri = triangulateCapRays(this.cam1, this.cam2, R, t, p.x1, p.y1, p.x2, p.y2, du2Px, p.ux2, p.uy2);
      if (!tri.valid) continue;
      const bar = intersectBarrelPlanes(this.cam1, this.cam2, R, p.x1, p.y1, p.ux1, p.uy1, p.x2, p.y2, p.ux2, p.uy2, du2Px);
      if (!bar) continue;
      Ts.push(tri.T);
      Ds.push(bar.d);
    }
    if (Ts.length < 15) throw new Error('Not enough tracked pivot frames — keep pen cap visible in both cameras.');

    // Trim leading/trailing 10% hover/landing tails when enough pivot frames exist
    let tUse = Ts;
    let dUse = Ds;
    if (Ts.length >= 25) {
      const cut = Math.floor(Ts.length * 0.10);
      tUse = Ts.slice(cut, Ts.length - cut);
      dUse = Ds.slice(cut, Ds.length - cut);
    }
    const nUse = tUse.length;

    // Measure angular swing std on trimmed pivot core (reject if user barely tilted the pen!)
    const meanDRaw = [0, 0, 0];
    for (let i = 0; i < nUse; i++) {
      meanDRaw[0] += dUse[i][0]; meanDRaw[1] += dUse[i][1]; meanDRaw[2] += dUse[i][2];
    }
    const meanDHat = normalize3(meanDRaw);
    let angSq = 0;
    for (const d of dUse) {
      const ang = Math.acos(Math.max(-1, Math.min(1, dot3(d, meanDHat)))) / DEG;
      angSq += ang * ang;
    }
    const swingStdDeg = Math.sqrt(angSq / nUse);
    if (swingStdDeg < 3.0) {
      throw new Error(`Swirl angle too small (${swingStdDeg.toFixed(1)}°) — pivot the pen top in a wider ~15–20° circle.`);
    }

    // 3-pass Huber IRLS (delta = 2.5 mm) so residual hover/slip frames cannot bias pen length Lu
    const weights = new Float64Array(nUse).fill(1.0);
    const huberDeltaMm = 2.5;
    let Lu = 0;
    let scaleMm = 0;
    const resMm = new Float64Array(nUse);

    for (let pass = 0; pass < 3; pass++) {
      let sumW = 0;
      const meanT = [0, 0, 0], meanD = [0, 0, 0];
      for (let i = 0; i < nUse; i++) {
        const w = weights[i];
        sumW += w;
        for (let k = 0; k < 3; k++) { meanT[k] += w * tUse[i][k]; meanD[k] += w * dUse[i][k]; }
      }
      if (!(sumW > 1e-9)) {
        throw new Error('Could not solve positive pen length — keep the nib planted on one spot while swirling the top.');
      }
      for (let k = 0; k < 3; k++) { meanT[k] /= sumW; meanD[k] /= sumW; }

      let num = 0, den = 0;
      for (let i = 0; i < nUse; i++) {
        const w = weights[i];
        const dT = sub3(tUse[i], meanT);
        const dD = sub3(dUse[i], meanD);
        num += w * dot3(dT, dD);
        den += w * dot3(dD, dD);
      }
      Lu = -num / Math.max(1e-12, den);
      if (!(Lu > 1e-4)) {
        throw new Error('Could not solve positive pen length — keep the nib planted on one spot while swirling the top.');
      }

      scaleMm = penLengthMm / Lu;
      const meanN = [0, 0, 0];
      const nibs = new Array(nUse);
      for (let i = 0; i < nUse; i++) {
        const n = add3(tUse[i], scale3(dUse[i], Lu));
        nibs[i] = n;
        const w = weights[i];
        meanN[0] += w * n[0]; meanN[1] += w * n[1]; meanN[2] += w * n[2];
      }
      meanN[0] /= sumW; meanN[1] /= sumW; meanN[2] /= sumW;

      for (let i = 0; i < nUse; i++) {
        const r = dist3(nibs[i], meanN) * scaleMm;
        resMm[i] = r;
        weights[i] = r <= huberDeltaMm ? 1.0 : huberDeltaMm / r;
      }
    }

    // Score RMS on the inlier core (requiring >= 80% of trimmed frames to stay within 6.5 mm of the planted dot)
    let inlierSq = 0;
    let inlierCnt = 0;
    let allSq = 0;
    for (let i = 0; i < nUse; i++) {
      const r = resMm[i];
      allSq += r * r;
      if (r <= 6.5) {
        inlierSq += r * r;
        inlierCnt++;
      }
    }
    const inlierFrac = inlierCnt / nUse;
    const pivotRmsMm = inlierCnt > 0 ? Math.sqrt(inlierSq / inlierCnt) : Math.sqrt(allSq / nUse);
    if (inlierFrac < 0.80 || pivotRmsMm > 6.5) {
      const reportRms = inlierFrac < 0.80 ? Math.sqrt(allSq / nUse) : pivotRmsMm;
      throw new Error(`Pivot nib residual too large (${reportRms.toFixed(1)} mm) — hold the nib firmly on one dot.`);
    }

    this.penLengthMm = penLengthMm;
    this.penScale = { Lu, scaleMm, pivotRmsMm, swingStdDeg };
    this._steps = { ...this._steps, pivot: [stream1, stream2] };
    return this.penScale;
  }

  /**
   * After Step 4 — fit all four steps together. The wave alone leaves the time offset, the click height and the camera turn free
   * to trade against each other; that the nib stood still in the pivot and stayed on one plane in both strokes ties them down.
   * Starts from the step-by-step solution and changes nothing unless the common error becomes smaller.
   */
  refineWithAllSteps(wave, pivot, horiz, vert) {
    const x0 = this.extrinsics, B0 = this.penScale.scaleMm, L = this.penLengthMm;
    const useRS = Math.abs(x0.tRead1Ms) > 1e-6 || Math.abs(x0.tRead2Ms) > 1e-6;
    const [e1, e2] = tangentBasis(x0.t);
    const pick = (s, n, cut = 0) => {
      const a = s.slice(Math.floor(s.length * cut), Math.ceil(s.length * (1 - cut))).filter((q) => q.valid);
      const step = a.length / Math.min(n, a.length);
      return Array.from({ length: Math.min(n, a.length) }, (_, i) => a[Math.floor(i * step)]);
    };
    const rs1Init = useRS ? { tReadMs: x0.tRead1Ms, imgH: this.cam1.h } : null;
    const rs2Init = useRS ? { tReadMs: x0.tRead2Ms, imgH: this.cam2.h } : null;
    const pickOnPlane = (streams, n, cut = 0.16) => {
      const s1 = streams[0], s2 = streams[1];
      if (!this.plane) return pick(s2, n, cut);
      const maxZMm = Math.max(1.5, (this.plane.zThreshMm ?? 1.0) * 1.25);
      const Lu0 = this.penScale.Lu;
      const contact = [];
      for (const q of s2) {
        if (!q.valid) continue;
        const tc = useRS ? rowCapTimestamp(q.t, q.y, this.cam2.h, x0.tRead2Ms) : q.t;
        const b = (useRS && resampleStreamAt(s2, tc, 120, rs2Init)) || q;
        const a = resampleStreamAt(s1, tc - x0.dt0Ms, 120, rs1Init);
        if (!a) continue;
        const tri = triangulateCapRays(this.cam1, this.cam2, x0.R, x0.t, a.x, a.y, b.x, b.y, x0.du2Px, b.ux, b.uy);
        if (!tri.valid) continue;
        const bar = intersectBarrelPlanes(this.cam1, this.cam2, x0.R, a.x, a.y, a.ux, a.uy, b.x, b.y, b.ux, b.uy, x0.du2Px);
        if (!bar) continue;
        const nib0 = add3(tri.T, scale3(bar.d, Lu0));
        const zMm = dot3(sub3(nib0, this.plane.p0), this.plane.np) * B0;
        if (zMm <= maxZMm && zMm >= -maxZMm * 2.5) contact.push(q);
      }
      if (contact.length < 12) return pick(s2, n, cut);
      const cnt = Math.min(n, contact.length);
      const step = contact.length / cnt;
      return Array.from({ length: cnt }, (_, i) => contact[Math.floor(i * step)]);
    };
    const parts = [[wave, pick(wave[1], 150, 0.02)], [pivot, pick(pivot[1], 70, 0.03)], [horiz, pickOnPlane(horiz, 40, 0.16)], [vert, pickOnPlane(vert, 40, 0.16)]];
    const huber = (r, d) => (Math.abs(r) <= d ? r : Math.sign(r) * Math.sqrt(2 * d * Math.abs(r) - d * d));
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    // p = turn (3), direction (2), click height px, time offset ms, readout 1 and 2 ms, log scale
    // Bounds are clamped inside unpack(p) so optimization and final parameters match 100%.
    const unpack = (p) => ({
      R: mul3x3(rodrigues([p[0], p[1], p[2]]), x0.R),
      t: normalize3(add3(x0.t, add3(scale3(e1, p[3]), scale3(e2, p[4])))),
      du2Px: clamp(x0.du2Px + p[5], -22, 22),
      dt0Ms: x0.dt0Ms + clamp(p[6], -25, 25),
      tRead1Ms: useRS ? clampTReadMs(p[7]) : 0,
      tRead2Ms: useRS ? clampTReadMs(p[8]) : 0,
      B: B0 * Math.exp(clamp(p[9], -0.15, 0.15)),
    });
    const inBounds = (pv) => {
      if (Math.abs(x0.du2Px + pv[5]) > 22) return false;
      if (Math.abs(pv[6]) > 25) return false;
      if (Math.abs(pv[9]) > 0.15) return false;
      if (Math.hypot(pv[0], pv[1], pv[2]) > 0.35) return false;
      if (Math.hypot(pv[3], pv[4]) > 0.35) return false;
      if (useRS && (Math.abs(pv[7]) > MAX_TREAD_MS || Math.abs(pv[8]) > MAX_TREAD_MS)) return false;
      return true;
    };
    let npRef = null;
    const CAP_MISS = 4.0; // 4 components * 4^2 = 64 (= 8^2)
    const NIB_MISS = 3.0;
    const residuals = (p) => {
      const q = unpack(p), out = [], nibs = [];
      const rs1 = useRS ? { tReadMs: q.tRead1Ms, imgH: this.cam1.h } : null, rs2 = useRS ? { tReadMs: q.tRead2Ms, imgH: this.cam2.h } : null;
      let validCaps = 0, validPivot = 0, validPlane = 0;
      parts.forEach(([streams, sub], k) => {
        const N = [];
        for (const s2 of sub) {
          const tc = useRS ? rowCapTimestamp(s2.t, s2.y, this.cam2.h, q.tRead2Ms) : s2.t;
          const b = (useRS && resampleStreamAt(streams[1], tc, 120, rs2)) || s2, a = resampleStreamAt(streams[0], tc - q.dt0Ms, 120, rs1);
          let nib = null;
          if (!a) {
            out.push(CAP_MISS, CAP_MISS, CAP_MISS, CAP_MISS);
          } else {
            const tri = triangulateCapRays(this.cam1, this.cam2, q.R, q.t, a.x, a.y, b.x, b.y, q.du2Px, b.ux, b.uy);
            const h1 = tri.valid ? projectPoint(this.cam1, tri.T) : null, h2 = h1 ? projectPoint(this.cam2, add3(mul3x3Vec(q.R, tri.T), q.t)) : null;
            if (!h2) {
              out.push(CAP_MISS, CAP_MISS, CAP_MISS, CAP_MISS);
            } else {
              const dx1 = h1[0] - a.x, dy1 = h1[1] - a.y;
              const dx2 = h2[0] - b.x - q.du2Px * b.ux, dy2 = h2[1] - b.y - q.du2Px * b.uy;
              out.push(
                huber(dx1 / 0.65, 3),
                huber(dy1 / 0.65, 3),
                huber(dx2 / 0.65, 3),
                huber(dy2 / 0.65, 3)
              );
              validCaps++;
              if (k > 0) {
                const bar = intersectBarrelPlanes(this.cam1, this.cam2, q.R, a.x, a.y, a.ux, a.uy, b.x, b.y, b.ux, b.uy, q.du2Px);
                if (bar) nib = add3(scale3(tri.T, q.B), scale3(bar.d, L));
              }
            }
          }
          if (k > 0) N.push(nib);
        }
        nibs.push(N);
      });
      // Pivot: the nib stands still. Strokes: both lie in one plane, and so does the pivot dot.
      const ok = nibs[1].filter(Boolean);
      validPivot = ok.length;
      const c = [0, 1, 2].map((k) => { const a = ok.map((n) => n[k]).sort((u, v) => u - v), m = a.slice(Math.floor(a.length * 0.2), Math.ceil(a.length * 0.8)); return m.reduce((u, v) => u + v, 0) / Math.max(1, m.length); });
      for (const n of nibs[1]) {
        if (n) {
          for (let k = 0; k < 3; k++) out.push(huber((n[k] - c[k]) / 1.2, 2.5));
        } else {
          out.push(NIB_MISS, NIB_MISS, NIB_MISS);
        }
      }
      const S = [...nibs[2], ...nibs[3]], G = S.filter(Boolean);
      validPlane = G.length;
      const m = [0, 1, 2].map((k) => G.reduce((u, n) => u + n[k], 0) / Math.max(1, G.length)), cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      for (const n of G) { const d = sub3(n, m); for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) cov[a][b] += d[a] * d[b]; }
      const ev = jacobiEigenSymmetric(cov, 40).vectors[2];
      let np = normalize3([ev[0], ev[1], ev[2]]);
      // Fix PCA normal orientation consistently against fixed baseline reference (prevents finite-diff sign flips!)
      if (npRef) {
        if (dot3(np, npRef) < 0) np = scale3(np, -1);
      } else if (dot3(np, scale3(m, -1)) < 0) {
        np = scale3(np, -1);
      }
      for (const n of S) out.push(n ? huber(dot3(sub3(n, m), np) / 0.9, 2) : NIB_MISS);
      const pivotPlaneRes = validPivot > 0 && validPlane > 0 ? huber(dot3(sub3(c, m), np) / 0.6, 2) : NIB_MISS;
      out.push(pivotPlaneRes, q.du2Px / 8, useRS ? (q.tRead1Ms - this.defaultTRead1Ms) / 5 : 0, useRS ? (q.tRead2Ms - this.defaultTRead2Ms) / 3 : 0);
      return { res: out, validCaps, validPivot, validPlane, np };
    };
    const sq = (r) => r.reduce((a, v) => a + v * v, 0), act = useRS ? [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] : [0, 1, 2, 3, 4, 5, 6, 9];
    const eps = [1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 0.05, 0.05, 0.2, 0.2, 2e-4];
    let p = [0, 0, 0, 0, 0, 0, 0, clampTReadMs(x0.tRead1Ms), clampTReadMs(x0.tRead2Ms), 0];
    let ev = residuals(p);
    if (ev.validCaps < 20 || ev.validPivot < 8 || ev.validPlane < 8) return false;
    npRef = ev.np;
    const minValidCaps = Math.ceil(ev.validCaps * 0.8);
    const minValidPivot = Math.ceil(ev.validPivot * 0.8);
    const minValidPlane = Math.ceil(ev.validPlane * 0.8);
    const validOk = (e) => e.validCaps >= minValidCaps && e.validPivot >= minValidPivot && e.validPlane >= minValidPlane;

    let r = ev.res, cost = sq(r), lam = 1e-2;
    const cost0 = cost;
    for (let it = 0; it < 25; it++) {
      const J = act.map((k) => {
        let step = eps[k];
        if (k === 5 && x0.du2Px + p[5] + step > 22) step = -eps[k];
        else if (k === 6 && p[6] + step > 25) step = -eps[k];
        else if (k === 7 && p[7] + step > MAX_TREAD_MS) step = -eps[k];
        else if (k === 8 && p[8] + step > MAX_TREAD_MS) step = -eps[k];
        else if (k === 9 && p[9] + step > 0.15) step = -eps[k];
        const q = [...p]; q[k] += step;
        const rq = residuals(q).res;
        return rq.map((v, i) => (v - r[i]) / step);
      });
      const A = J.map((a) => J.map((b) => a.reduce((u, v, i) => u + v * b[i], 0))), g = J.map((a) => -a.reduce((u, v, i) => u + v * r[i], 0));
      let gain = 0;
      for (let tries = 0; tries < 6 && !gain; tries++) {
        const d = solveLinear(A.map((row, i) => Float64Array.from(row, (v, j) => (i === j ? v + lam * (v + 1e-9) : v))), Float64Array.from(g));
        if (d) {
          const q = [...p]; act.forEach((k, i) => { q[k] += d[i]; });
          if (inBounds(q)) {
            const evq = residuals(q), cq = sq(evq.res);
            if (validOk(evq) && cq < cost) { gain = (cost - cq) / cost; p = q; r = evq.res; cost = cq; lam = Math.max(1e-7, lam * 0.3); break; }
          }
        }
        lam *= 5;
      }
      if (gain < 1e-6) break;
    }
    if (!(cost < cost0)) return false;
    const q = unpack(p);

    // Recompute wave reprojPx & pivot pivotRmsMm cleanly for the refined calibration
    const rsOpts = { cam1: this.cam1, cam2: this.cam2, tRead1Ms: q.tRead1Ms, tRead2Ms: q.tRead2Ms };
    let reprojPx = x0.reprojPx;
    const wavePairs = StereoCalibrator.buildSyncPairs(wave[0], wave[1], q.dt0Ms, 300, rsOpts);
    const waveErrs = [];
    for (const wp of wavePairs) {
      const tri = triangulateCapRays(this.cam1, this.cam2, q.R, q.t, wp.x1, wp.y1, wp.x2, wp.y2, q.du2Px, wp.ux2, wp.uy2);
      if (!tri.valid) continue;
      const p1Hat = projectPoint(this.cam1, tri.T);
      const p2Hat = projectPoint(this.cam2, add3(mul3x3Vec(q.R, tri.T), q.t));
      if (!p1Hat || !p2Hat) continue;
      const err1 = Math.hypot(p1Hat[0] - wp.x1, p1Hat[1] - wp.y1);
      const err2 = Math.hypot(p2Hat[0] - (wp.x2 + q.du2Px * wp.ux2), p2Hat[1] - (wp.y2 + q.du2Px * wp.uy2));
      const err = 0.5 * (err1 + err2);
      if (err < 8.0) waveErrs.push(err);
    }
    if (waveErrs.length >= 12) {
      const rp = Math.sqrt(waveErrs.reduce((s, e) => s + e * e, 0) / waveErrs.length);
      if (Number.isFinite(rp)) reprojPx = rp;
    }

    let pivotRmsMm = this.penScale.pivotRmsMm;
    const LuNew = L / q.B;
    const pivPairs = StereoCalibrator.buildSyncPairs(pivot[0], pivot[1], q.dt0Ms, 400, rsOpts);
    const pivNibs = [];
    for (const pp of pivPairs) {
      const tri = triangulateCapRays(this.cam1, this.cam2, q.R, q.t, pp.x1, pp.y1, pp.x2, pp.y2, q.du2Px, pp.ux2, pp.uy2);
      if (!tri.valid) continue;
      const bar = intersectBarrelPlanes(this.cam1, this.cam2, q.R, pp.x1, pp.y1, pp.ux1, pp.uy1, pp.x2, pp.y2, pp.ux2, pp.uy2, q.du2Px);
      if (!bar) continue;
      pivNibs.push(add3(tri.T, scale3(bar.d, LuNew)));
    }
    if (pivNibs.length >= 10) {
      const mn = [0, 0, 0];
      for (const n of pivNibs) { mn[0] += n[0]; mn[1] += n[1]; mn[2] += n[2]; }
      mn[0] /= pivNibs.length; mn[1] /= pivNibs.length; mn[2] /= pivNibs.length;
      let resSq = 0;
      for (const n of pivNibs) { const d = dist3(n, mn) * q.B; resSq += d * d; }
      const pr = Math.sqrt(resSq / pivNibs.length);
      if (Number.isFinite(pr)) pivotRmsMm = pr;
    }

    this.extrinsics = { ...x0, R: q.R, t: q.t, dt0Ms: q.dt0Ms, du2Px: q.du2Px, tRead1Ms: q.tRead1Ms, tRead2Ms: q.tRead2Ms, reprojPx, jointCost: [cost0, cost] };
    this.penScale = { ...this.penScale, Lu: LuNew, scaleMm: q.B, pivotRmsMm };
    return true;
  }

  /** Helper: reconstruct 3D nib points for a calibration stroke on the hidden paper. */
  _reconstructNibPoints(stream1, stream2) {
    const { R, t, dt0Ms, du2Px, tRead1Ms = 0, tRead2Ms = 0 } = this.extrinsics;
    const { Lu } = this.penScale;
    const pairs = StereoCalibrator.buildSyncPairs(stream1, stream2, dt0Ms, 400, {
      cam1: this.cam1, cam2: this.cam2, tRead1Ms, tRead2Ms,
    });
    const nibs = [];
    for (const p of pairs) {
      const tri = triangulateCapRays(this.cam1, this.cam2, R, t, p.x1, p.y1, p.x2, p.y2, du2Px, p.ux2, p.uy2);
      if (!tri.valid) continue;
      const bar = intersectBarrelPlanes(this.cam1, this.cam2, R, p.x1, p.y1, p.ux1, p.uy1, p.x2, p.y2, p.ux2, p.uy2, du2Px);
      if (!bar) continue;
      nibs.push(add3(tri.T, scale3(bar.d, Lu)));
    }
    return nibs;
  }

  /**
   * Step 3 — 3D Paper Plane & Metric Page Frame from a horizontal stroke (Left->Right)
   * and a vertical stroke (Top->Bottom) drawn on the hidden paper!
   *
   * Robust to realistic pen lifts at start/end of Steps 3–4: trims 12% takeoff/landing tails
   * and runs asymmetric lower-envelope IRLS plane fitting so elevated air points (z > 0)
   * never tilt the desk plane or blow up `sigmaZMm` / `zThreshMm`.
   */
  solvePaperPlaneFromL(horiz1, horiz2, vert1, vert2) {
    if (!this.extrinsics || !this.penScale) {
      throw new Error('Complete Steps 1 and 2 before calibrating the paper plane.');
    }
    const hNibs = this._reconstructNibPoints(horiz1, horiz2);
    const vNibs = this._reconstructNibPoints(vert1, vert2);
    if (hNibs.length < 8 || vNibs.length < 8) {
      throw new Error('Not enough tracked frames on the horizontal or vertical stroke.');
    }

    const { scaleMm } = this.penScale;
    const trimStroke = (arr) => {
      const cut = Math.min(Math.floor(arr.length * 0.15), Math.max(0, Math.floor((arr.length - 8) / 2)));
      return cut > 0 ? arr.slice(cut, arr.length - cut) : arr;
    };
    const hCore = trimStroke(hNibs);
    const vCore = trimStroke(vNibs);
    const all = [...hCore, ...vCore];

    const fitWeightedPlane = (pts, weights) => {
      let wSum = 0;
      const c = [0, 0, 0];
      for (let i = 0; i < pts.length; i++) {
        const w = weights ? weights[i] : 1;
        if (w <= 0) continue;
        wSum += w;
        c[0] += w * pts[i][0];
        c[1] += w * pts[i][1];
        c[2] += w * pts[i][2];
      }
      if (wSum <= 1e-12) return null;
      c[0] /= wSum; c[1] /= wSum; c[2] /= wSum;
      const cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      for (let i = 0; i < pts.length; i++) {
        const w = weights ? weights[i] : 1;
        if (w <= 0) continue;
        const d = sub3(pts[i], c);
        for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) cov[a][b] += w * d[a] * d[b];
      }
      const eig = jacobiEigenSymmetric(cov, 40);
      let n = normalize3([eig.vectors[2][0], eig.vectors[2][1], eig.vectors[2][2]]);
      // Orient normal strictly TOWARD cameras (Cam 1 is at origin, so O1 - p0 = -p0)
      if (dot3(n, scale3(c, -1)) < 0) n = scale3(n, -1);
      return { p0: c, np: n };
    };

    const pctSorted = (sorted, q) => {
      if (sorted.length === 0) return 0;
      const idx = (sorted.length - 1) * q;
      const lo = Math.floor(idx);
      const hi = Math.min(sorted.length - 1, lo + 1);
      const w = idx - lo;
      return sorted[lo] * (1 - w) + sorted[hi] * w;
    };

    // Initial SVD plane + 6-pass asymmetric lower-envelope IRLS to reject lifted start/end air points!
    let planeFit = fitWeightedPlane(all, null);
    let p0 = planeFit.p0;
    let np = planeFit.np;
    const weights = new Float64Array(all.length).fill(1);

    for (let iter = 0; iter < 6; iter++) {
      const zs = all.map((p) => dot3(sub3(p, p0), np) * scaleMm);
      const zSorted = [...zs].sort((a, b) => a - b);
      // Lower 25th percentile lies strictly on the solid desk even when 40%+ of samples are lifted!
      const zFloor = pctSorted(zSorted, 0.25);
      const lowAbs = zs.filter((z) => z <= zFloor + 1.8).map((z) => Math.abs(z - zFloor));
      const mad = Math.max(0.22, Math.min(1.5, 1.4826 * medianSorted(lowAbs.length >= 6 ? lowAbs : zs.map((z) => Math.abs(z - zFloor)))));
      const upCut = Math.max(0.90, 2.5 * mad);
      let active = 0;
      for (let i = 0; i < all.length; i++) {
        const dz = zs[i] - zFloor;
        if (dz > upCut) {
          weights[i] = 0;
        } else if (dz > 0) {
          const r = dz / (1.8 * mad);
          weights[i] = 1 / (1 + r * r);
          active++;
        } else {
          const r = dz / (2.6 * mad);
          weights[i] = 1 / (1 + r * r);
          active++;
        }
      }
      if (active < 10) break;
      const next = fitWeightedPlane(all, weights);
      if (next) {
        p0 = next.p0;
        np = next.np;
      }
    }

    // Re-center p0 height strictly on the on-paper inliers' median Z = 0
    const zAll = all.map((p) => dot3(sub3(p, p0), np) * scaleMm);
    const zAllSorted = [...zAll].sort((a, b) => a - b);
    const zLowRef = pctSorted(zAllSorted, 0.25);
    const lowDev = zAll.filter((z) => z <= zLowRef + 1.8).map((z) => Math.abs(z - zLowRef));
    const madFinal = Math.max(0.20, Math.min(1.5, 1.4826 * medianSorted(lowDev.length >= 6 ? lowDev : zAll.map(Math.abs))));
    const inlierCutMm = Math.max(0.90, 2.5 * madFinal);

    const onPaperZ = zAll.filter((z) => z <= zLowRef + inlierCutMm && z >= zLowRef - 2.5 * inlierCutMm);
    const zShiftMm = onPaperZ.length >= 8 ? medianSorted(onPaperZ) : 0;
    p0 = add3(p0, scale3(np, zShiftMm / scaleMm));

    // Filter horizontal & vertical strokes strictly to desk-contact inliers before computing ex, ey!
    const filterInliers = (arr) => {
      const keep = arr.filter((p) => {
        const z = dot3(sub3(p, p0), np) * scaleMm;
        return z <= inlierCutMm && z >= -2.5 * inlierCutMm;
      });
      return keep.length >= 6 ? keep : arr;
    };
    const hInl = filterInliers(hCore);
    const vInl = filterInliers(vCore);

    // Horizontal & vertical stroke directions (average of first/last 20% of desk-contact inliers)
    const meanSlice = (arr, a, b) => {
      const m = [0, 0, 0];
      const cnt = Math.max(1, b - a);
      for (let i = a; i < b; i++) { m[0] += arr[i][0]; m[1] += arr[i][1]; m[2] += arr[i][2]; }
      return [m[0] / cnt, m[1] / cnt, m[2] / cnt];
    };
    const hK = Math.max(2, Math.floor(hInl.length * 0.2));
    const vK = Math.max(2, Math.floor(vInl.length * 0.2));
    const hDir = sub3(meanSlice(hInl, hInl.length - hK, hInl.length), meanSlice(hInl, 0, hK));
    const vDir = sub3(meanSlice(vInl, vInl.length - vK, vInl.length), meanSlice(vInl, 0, vK));

    const hProj = sub3(hDir, scale3(np, dot3(hDir, np)));
    const vProj = sub3(vDir, scale3(np, dot3(vDir, np)));
    const hLen = norm3(hProj);
    const vLen = norm3(vProj);
    if (!(hLen >= 1e-4) || !(vLen >= 1e-4)) {
      throw new Error('Horizontal or vertical calibration stroke was too short — draw two clear straight strokes on the paper.');
    }
    const ex = scale3(hProj, 1 / hLen);
    const vHat = scale3(vProj, 1 / vLen);
    if (norm3(cross3(ex, vHat)) < 0.15) {
      throw new Error('Horizontal and vertical calibration strokes were nearly collinear — draw them roughly perpendicular (an "L").');
    }
    let ey = normalize3(cross3(np, ex));
    if (dot3(ey, vProj) < 0) ey = scale3(ey, -1);

    // Compute sigmaZMm strictly from on-paper inliers (robust against lifted stroke ends!)
    const inlierZs = [...hInl, ...vInl].map((p) => dot3(sub3(p, p0), np) * scaleMm);
    let zSq = 0;
    for (const z of inlierZs) zSq += z * z;
    const zRmsInl = Math.sqrt(zSq / Math.max(1, inlierZs.length));
    const zMadInl = 1.4826 * medianSorted(inlierZs.map(Math.abs));
    const sigmaZMm = Math.min(zRmsInl, Math.max(0.15, zMadInl * 1.15));
    const zThreshMm = Math.max(0.95, Math.min(2.2, 2.4 * sigmaZMm));

    this.plane = { p0, ex, ey, np, sigmaZMm, zThreshMm };
    if (this._steps?.pivot && !this._steps.joint) {
      this._steps.joint = true;
      const before = [this.extrinsics, this.penScale, this.plane];
      const oldSigmaZ = this.plane.sigmaZMm;
      try {
        if (this.refineWithAllSteps(this._steps.wave, this._steps.pivot, [horiz1, horiz2], [vert1, vert2])) {
          const newPlane = this.solvePaperPlaneFromL(horiz1, horiz2, vert1, vert2);
          if (!newPlane || !Number.isFinite(newPlane.sigmaZMm) || newPlane.sigmaZMm > oldSigmaZ * 1.15 + 0.08) {
            [this.extrinsics, this.penScale, this.plane] = before;
          }
        }
      } catch {
        [this.extrinsics, this.penScale, this.plane] = before;
      }
      this._steps.joint = false;
    }
    return this.plane;
  }

  getCalibrationModel() {
    if (!this.extrinsics || !this.penScale || !this.plane) return null;
    return {
      cam1: normalizeCamIntrinsics(this.cam1),
      cam2: normalizeCamIntrinsics(this.cam2),
      penLengthMm: this.penLengthMm,
      tRead1Ms: clampTReadMs(this.extrinsics.tRead1Ms ?? this.defaultTRead1Ms),
      tRead2Ms: clampTReadMs(this.extrinsics.tRead2Ms ?? this.defaultTRead2Ms),
      ...this.extrinsics,
      ...this.penScale,
      ...this.plane,
      calibratedAt: Date.now(),
    };
  }
}

// ─── 11-State Rigid-Rod IEKF & RTS Matrix Helpers (Float64) ─────────────────

const STATE_DIM = 11;
const EKF_MAX_M = 9;
const QUAD_IDX = new Int32Array([0, 1, 2, 6, 7]);
const INIT_P_DIAG = new Float64Array([4.0, 4.0, 4.0, 25000.0, 25000.0, 4000.0, 0.02, 0.02, 25.0, 25.0, 0.15]);

/** Stereographic barrel map around straight-down [0, 0, -1] in paper frame (zero gimbal lock). */
function dFromStereo(tx, ty) {
  const r2 = tx * tx + ty * ty;
  const invD = 1 / (1 + r2);
  return [2 * tx * invD, 2 * ty * invD, (r2 - 1) * invD];
}

/** Inverse stereographic map: unit downward barrel vector in paper frame -> (tx, ty). */
function stereoFromD(dp) {
  const den = Math.max(0.15, 1 - dp[2]);
  return [dp[0] / den, dp[1] / den];
}

/** Analytic 3x2 Jacobian ∂d_p / ∂(tx, ty) for stereographic barrel map. */
function dJacStereo(tx, ty) {
  const d = 1 + tx * tx + ty * ty;
  const invD2 = 1 / (d * d);
  const dtx = [2 * (1 - tx * tx + ty * ty) * invD2, -4 * tx * ty * invD2, 4 * tx * invD2];
  const dty = [-4 * tx * ty * invD2, 2 * (1 + tx * tx - ty * ty) * invD2, 4 * ty * invD2];
  return [dtx, dty];
}

function matMulFlatInto(A, B, C, m, k, n) {
  const mn = m * n;
  for (let i = 0; i < mn; i++) C[i] = 0;
  for (let i = 0; i < m; i++) {
    const io = i * k, co = i * n;
    for (let p = 0; p < k; p++) {
      const a = A[io + p];
      if (a === 0) continue;
      const bo = p * n;
      for (let j = 0; j < n; j++) C[co + j] += a * B[bo + j];
    }
  }
  return C;
}

function matMulBTFlatInto(A, B, C, m, k, n) {
  for (let i = 0; i < m; i++) {
    const io = i * k, co = i * n;
    for (let j = 0; j < n; j++) {
      const jo = j * k;
      let s = 0;
      for (let p = 0; p < k; p++) s += A[io + p] * B[jo + p];
      C[co + j] = s;
    }
  }
  return C;
}

function symmetrizeFlat(P, n) {
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const v = 0.5 * (P[i * n + j] + P[j * n + i]);
      P[i * n + j] = P[j * n + i] = v;
    }
  }
}

/** Solve n x n linear system A * X = B (flat row-major) into pre-allocated scratch buffers M (n*n) and X (n*k). */
function solveMultiRHSInto(A, B, n, k, M, X) {
  const nn = n * n, nk = n * k;
  for (let i = 0; i < nn; i++) M[i] = A[i];
  for (let i = 0; i < nk; i++) X[i] = B[i];

  for (let col = 0; col < n; col++) {
    let piv = col;
    let best = Math.abs(M[col * n + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r * n + col]);
      if (v > best) { best = v; piv = r; }
    }
    if (!(best >= 1e-12)) {
      if (!Number.isFinite(best)) return null;
      // Tiny diagonal ridge fallback for near-singular covariance blocks
      M[col * n + col] += 1e-10;
      best = Math.abs(M[col * n + col]);
      if (!(best >= 1e-14) || !Number.isFinite(best)) return null;
    } else if (!Number.isFinite(best)) {
      return null;
    }
    if (piv !== col) {
      for (let j = col; j < n; j++) {
        const tmp = M[col * n + j]; M[col * n + j] = M[piv * n + j]; M[piv * n + j] = tmp;
      }
      for (let j = 0; j < k; j++) {
        const tmp = X[col * k + j]; X[col * k + j] = X[piv * k + j]; X[piv * k + j] = tmp;
      }
    }
    const inv = 1 / M[col * n + col];
    if (!Number.isFinite(inv)) return null;
    for (let j = col; j < n; j++) M[col * n + j] *= inv;
    for (let j = 0; j < k; j++) X[col * k + j] *= inv;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r * n + col];
      if (f === 0) continue;
      for (let j = col; j < n; j++) M[r * n + j] -= f * M[col * n + j];
      for (let j = 0; j < k; j++) X[r * k + j] -= f * X[col * k + j];
    }
  }
  return X;
}

/** Solve n x n linear system A * X = B (where B is n x k flat row-major) via partial-pivoting elimination. */
function solveMultiRHS(A, B, n, k) {
  return solveMultiRHSInto(A, B, n, k, new Float64Array(n * n), new Float64Array(n * k));
}

function buildTransitionFQInto(dt, F, Q) {
  F.fill(0);
  for (let i = 0; i < STATE_DIM; i++) F[i * STATE_DIM + i] = 1;
  F[0 * STATE_DIM + 3] = dt;
  F[1 * STATE_DIM + 4] = dt;
  F[2 * STATE_DIM + 5] = dt;
  F[6 * STATE_DIM + 8] = dt;
  F[7 * STATE_DIM + 9] = dt;

  Q.fill(0);
  const dt2 = dt * dt;
  const dt3 = dt2 * dt;
  const addCWNA = (pIdx, vIdx, q) => {
    Q[pIdx * STATE_DIM + pIdx] = (q * dt3) / 3;
    Q[pIdx * STATE_DIM + vIdx] = (q * dt2) / 2;
    Q[vIdx * STATE_DIM + pIdx] = (q * dt2) / 2;
    Q[vIdx * STATE_DIM + vIdx] = q * dt;
  };
  // Physically grounded handwriting & rigid-rod grip-fulcrum CWNA spectral densities:
  // XY (~12 Hz), Z (~13 Hz for crisp 25ms pen lifts), barrel tilt matched to ~60mm human finger fulcrum,
  // with moderate fulcrum correlation (rho = 0.82) that still leaves pure arm translation unimpeded.
  const qXY = 1.2e5;
  const qZ = 1.2e5;
  const qT = 7.8;
  addCWNA(0, 3, qXY);
  addCWNA(1, 4, qXY);
  addCWNA(2, 5, qZ);
  addCWNA(6, 8, qT);
  addCWNA(7, 9, qT);
  const qNT = 0.82 * Math.sqrt(qXY * qT);
  const addCross = (p1, v1, p2, v2, q) => {
    const pp = (q * dt3) / 3, pv = (q * dt2) / 2, vv = q * dt;
    Q[p1 * STATE_DIM + p2] = Q[p2 * STATE_DIM + p1] = pp;
    Q[p1 * STATE_DIM + v2] = Q[v2 * STATE_DIM + p1] = pv;
    Q[v1 * STATE_DIM + p2] = Q[p2 * STATE_DIM + v1] = pv;
    Q[v1 * STATE_DIM + v2] = Q[v2 * STATE_DIM + v1] = vv;
  };
  addCross(0, 3, 6, 8, qNT);
  addCross(1, 4, 7, 9, qNT);
  Q[10 * STATE_DIM + 10] = 0.015 * dt; // online paper Z-drift random walk (tracks ~0.7 deg plane tilt down page)
}

function setInitialP(P) {
  P.fill(0);
  for (let i = 0; i < STATE_DIM; i++) P[i * STATE_DIM + i] = INIT_P_DIAG[i];
  return P;
}

function makeInitialP() {
  return setInitialP(new Float64Array(STATE_DIM * STATE_DIM));
}

// ─── StereoReconstructor (11-State Rigid-Rod IEKF + RTS + Epipolar Priors) ──

export class StereoReconstructor {
  constructor(calib = null) {
    this.calib = calib;
    this.geo = null;
    this.buf1 = [];
    this.buf2 = [];
    this.maxBuf = 80;
    // Pre-allocated zero-GC scratch buffers for 60 fps live IEKF steps
    this._ekf = {
      F: new Float64Array(STATE_DIM * STATE_DIM),
      Q: new Float64Array(STATE_DIM * STATE_DIM),
      xPred: new Float64Array(STATE_DIM),
      PPred: new Float64Array(STATE_DIM * STATE_DIM),
      FP: new Float64Array(STATE_DIM * STATE_DIM),
      xCur: new Float64Array(STATE_DIM),
      xNext: new Float64Array(STATE_DIM),
      H: new Float64Array(EKF_MAX_M * STATE_DIM),
      rVec: new Float64Array(EKF_MAX_M),
      Rdiag: new Float64Array(EKF_MAX_M),
      HP: new Float64Array(EKF_MAX_M * STATE_DIM),
      S: new Float64Array(EKF_MAX_M * EKF_MAX_M),
      solveM: new Float64Array(EKF_MAX_M * EKF_MAX_M),
      Kt: new Float64Array(EKF_MAX_M * STATE_DIM),
      K: new Float64Array(STATE_DIM * EKF_MAX_M),
      yLin: new Float64Array(EKF_MAX_M),
      finalH: new Float64Array(EKF_MAX_M * STATE_DIM),
      finalK: new Float64Array(STATE_DIM * EKF_MAX_M),
      finalR: new Float64Array(EKF_MAX_M),
      IKH: new Float64Array(STATE_DIM * STATE_DIM),
      tmpP: new Float64Array(STATE_DIM * STATE_DIM),
      PUpd: new Float64Array(STATE_DIM * STATE_DIM),
      hv: new Float64Array(5),
    };
    this._rebuildGeoCache();
    this.resetState();
  }

  setCalibration(calib) {
    this.calib = calib;
    this._rebuildGeoCache();
    this.resetState();
  }

  /**
   * Update calibration pose in place (e.g. after 3-DOF bump recovery) while preserving
   * learned online clock drift (`dt0DriftMs`), ring buffers (`buf1`, `buf2`), and writer
   * grip-lean statistics (`meanTx`, `meanTy`), clearing only stale bump-alert state.
   */
  updateCalibrationPose(calib) {
    this.calib = calib;
    this._rebuildGeoCache();
    this.badMissStreak = 0;
    this.bumpWarning = false;
    this.bumpAlert = false;
    this.lastMissMm = 0;
    if (this._drift) {
      this._resetDriftBatch(null);
      this._drift.lastObs1 = null;
    }
    if (this._live) {
      this._live.initialized = false;
      this._live.lastT = null;
      this._live.lastSample = null;
      this._live.reacquireGrace = 0;
      setInitialP(this._live.P);
    }
  }

  _rebuildGeoCache() {
    if (!this.calib || !this.calib.p0 || !this.calib.ex || !this.calib.ey || !this.calib.np) {
      this.geo = null;
      return;
    }
    const cam1 = normalizeCamIntrinsics(this.calib.cam1);
    const cam2 = normalizeCamIntrinsics(this.calib.cam2);
    const { R, t, Lu, scaleMm, p0, ex, ey, np } = this.calib;
    const Lmm = Lu * scaleMm;
    const p0Mm = scale3(p0, scaleMm);
    const tMm = scale3(t, scaleMm);
    const O2Mm = scale3(mul3x3TVec(R, tMm), -1);
    const A1 = [
      [ex[0], ey[0], np[0]],
      [ex[1], ey[1], np[1]],
      [ex[2], ey[2], np[2]],
    ];
    const A2 = mul3x3(R, A1);
    const b1 = p0Mm;
    const b2 = add3(mul3x3Vec(R, p0Mm), tMm);
    const F = computeFundamentalMatrix({ ...this.calib, cam1, cam2 });
    const tRead1Ms = clampTReadMs(this.calib.tRead1Ms ?? 0);
    const tRead2Ms = clampTReadMs(this.calib.tRead2Ms ?? 0);
    this.geo = {
      cam1, cam2, R, t, Lu, scaleMm, Lmm, p0Mm, tMm, O2Mm, A1, A2, b1, b2, F,
      tRead1Ms, tRead2Ms,
      rs1: Math.abs(tRead1Ms) > 1e-6 ? { tReadMs: tRead1Ms, imgH: cam1.h } : null,
      rs2: Math.abs(tRead2Ms) > 1e-6 ? { tReadMs: tRead2Ms, imgH: cam2.h } : null,
    };
  }

  get dt0Ms() {
    return (this.calib?.dt0Ms ?? 0) + this.dt0DriftMs;
  }

  getClockDriftMs() {
    return this.dt0DriftMs;
  }

  /**
   * Snap online clock drift (e.g. after 1D Continuity Camera transport-jump recovery)
   * while keeping ring buffers and writer grip-lean priors intact.
   */
  setClockDriftMs(driftMs) {
    if (!Number.isFinite(driftMs)) return;
    this.dt0DriftMs = Math.max(-90, Math.min(90, driftMs));
    this.badMissStreak = 0;
    this.bumpWarning = false;
    this.bumpAlert = false;
    this.lastMissMm = 0;
    if (this._drift) {
      this._resetDriftBatch(null);
      this._drift.lastObs1 = null;
    }
    if (this._live) {
      this._live.initialized = false;
      this._live.lastT = null;
      this._live.lastSample = null;
      this._live.reacquireGrace = 0;
      setInitialP(this._live.P);
    }
  }

  reset() {
    this.resetState();
  }

  _resetDriftBatch(tStart = null) {
    const d = this._drift;
    d.batchStartT = tStart;
    d.sumG = 0;
    d.sumE = 0;
    d.sumGE = 0;
    d.sumG2 = 0;
    d.count = 0;
    d.posCount = 0;
    d.negCount = 0;
  }

  /**
   * Slow online clock-drift estimator (bounded to [-90, +90] ms, <= +-0.15 ms per 2.0 s batch).
   * Uses signed undistorted Cam 1 epipolar residual `e = a*x1u + b*y1u + c` and undistorted pixel
   * velocity `(vx1, vy1)` with derivative `de/d(dt_ms) = -(a*vx1 + b*vy1)/1000`.
   * Requires both positive and negative velocity projections (>= 5 each) in the same 2 s batch
   * and mean-centers `(g, e)` so constant spatial offsets average to 0 while real drift converges.
   */
  _updateClockDrift(tTarget, obs1, obs2, s1, s2, missMm, watchdog) {
    const d = this._drift;
    const F = this.geo?.F;
    if (!F || !obs1 || !obs2 || !Number.isFinite(tTarget)) return;

    if (watchdog.bumpWarning) {
      this._resetDriftBatch(null);
      d.lastObs1 = null;
      return;
    }

    const normConf = (c) => (!Number.isFinite(c) ? 1.0 : c > 1.0 ? c / 100.0 : c);
    const confOk = normConf(s1.confidence) >= 0.5 && normConf(s2.confidence) >= 0.5;

    const cam1 = this.geo.cam1;
    let vx1 = Number.isFinite(s1.vx) ? s1.vx : NaN;
    let vy1 = Number.isFinite(s1.vy) ? s1.vy : NaN;
    if (Number.isFinite(vx1) && Number.isFinite(vy1) && (cam1.k1 || cam1.k2)) {
      const dtE = 0.002;
      const [x1u2, y1u2] = undistortPixel(cam1, s1.x + vx1 * dtE, s1.y + vy1 * dtE);
      vx1 = (x1u2 - obs1.x) / dtE;
      vy1 = (y1u2 - obs1.y) / dtE;
    } else if (!(Number.isFinite(vx1) && Number.isFinite(vy1)) && d.lastObs1) {
      const dtS = (tTarget - d.lastObs1.t) / 1000;
      if (dtS >= 0.004 && dtS <= 0.10) {
        vx1 = (obs1.x - d.lastObs1.x) / dtS;
        vy1 = (obs1.y - d.lastObs1.y) / dtS;
      }
    }
    d.lastObs1 = { t: tTarget, x: obs1.x, y: obs1.y };

    if (!confOk || !(missMm < 2.5) || !Number.isFinite(vx1) || !Number.isFinite(vy1)) {
      return;
    }

    const l1 = mul3x3TVec(F, [obs2.x, obs2.y, 1]);
    const ln = Math.hypot(l1[0], l1[1]);
    if (!(ln > 1e-12)) return;
    const a = l1[0] / ln;
    const b = l1[1] / ln;
    const c = l1[2] / ln;

    const vProj = a * vx1 + b * vy1;
    if (Math.abs(vProj) <= 80) return;

    const e = a * obs1.x + b * obs1.y + c;
    if (!Number.isFinite(e) || Math.abs(e) > 15.0) return;

    // Increasing dt0Ms samples Cam 1 earlier (tTarget - dt0Ms), shifting x1 by -v1 * d(dt)/1000:
    //   e(dt) ≈ c0 - g * (dt_true - dt),  where g = de/d(dt_ms) = -(a*vx1 + b*vy1) / 1000.
    const g = -vProj / 1000;

    const flushBatch = () => {
      if (d.posCount >= 5 && d.negCount >= 5 && d.count >= 10) {
        const n = d.count;
        const meanG = d.sumG / n;
        const meanE = d.sumE / n;
        const covGE = d.sumGE - n * meanG * meanE;
        const varG = Math.max(0, d.sumG2 - n * meanG * meanG);
        const delta = Math.max(-0.15, Math.min(0.15, -covGE / (varG + 1e-4)));
        if (Number.isFinite(delta)) {
          this.dt0DriftMs = Math.max(-90, Math.min(90, this.dt0DriftMs + delta));
        }
      }
    };

    if (d.batchStartT === null || tTarget < d.batchStartT) {
      this._resetDriftBatch(tTarget);
    } else if (tTarget - d.batchStartT > 4000) {
      flushBatch();
      this._resetDriftBatch(tTarget);
    }

    d.sumG += g;
    d.sumE += e;
    d.sumGE += g * e;
    d.sumG2 += g * g;
    d.count++;
    if (g > 0) d.posCount++;
    else if (g < 0) d.negCount++;

    if (tTarget - d.batchStartT >= 2000) {
      flushBatch();
      this._resetDriftBatch(tTarget);
    }
  }

  _createFilterState() {
    return {
      initialized: false,
      x: new Float64Array(STATE_DIM),
      P: makeInitialP(),
      lastT: null,
      lastPenDown: true,
      lastGoodD: null,
      lastGoodLam1: null,
      lastGoodLam2: null,
      lastSample: null,
      meanTx: 0,
      meanTy: 0,
      hasMeanTilt: false,
      reacquireGrace: 0,
      seedBz: 0,
      highDzStreak: 0,
      highDzMin: Infinity,
    };
  }

  resetState() {
    this.buf1 = [];
    this.buf2 = [];
    this._live = this._createFilterState();
    this.lastGoodD = null;
    this.lastGoodLam1 = null;
    this.lastGoodLam2 = null;
    this.lastGoodT = null;
    this.lastPenDown = true;
    this.badMissStreak = 0;
    this.bumpWarning = false;
    this.bumpAlert = false;
    this.lastMissMm = 0;
    this.dt0DriftMs = 0;
    this._drift = {
      batchStartT: null,
      sumG: 0,
      sumE: 0,
      sumGE: 0,
      sumG2: 0,
      count: 0,
      posCount: 0,
      negCount: 0,
      lastObs1: null,
    };
  }

  pushCam1(sample) {
    this.buf1.push(sample);
    if (this.buf1.length > this.maxBuf) this.buf1.shift();
  }

  pushCam2(sample) {
    this.buf2.push(sample);
    if (this.buf2.length > this.maxBuf) this.buf2.shift();
  }

  /** Project 3D nib N (in stereo baseline units) into metric page coordinates (xMm, yMm, zMm). */
  _projectNibToPage(N) {
    const { p0, ex, ey, np, scaleMm } = this.calib;
    const rel = sub3(N, p0);
    return {
      xMm: dot3(rel, ex) * scaleMm,
      yMm: dot3(rel, ey) * scaleMm,
      zMm: dot3(rel, np) * scaleMm,
    };
  }

  /** Extract public output sample object from an 11-state vector `x`. */
  _formatStateOutput(x, state, { tTarget, zValid, fallback, missMm, bumpAlert, updateHyst = true }) {
    const { A1, A2, b1, b2, Lmm, scaleMm } = this.geo;
    const zThreshMm = Math.max(0.95, this.calib.zThreshMm ?? 1.0);
    const dPage = dFromStereo(x[6], x[7]);
    const d = mul3x3Vec(A1, dPage);
    const Tp = [x[0] - Lmm * dPage[0], x[1] - Lmm * dPage[1], x[2] - Lmm * dPage[2]];
    const T1 = add3(mul3x3Vec(A1, Tp), b1);
    const T2 = add3(mul3x3Vec(A2, Tp), b2);
    const lam1 = norm3(T1) / scaleMm;
    const lam2 = norm3(T2) / scaleMm;
    const zMm = x[2] - x[10];

    let penDown = state.lastPenDown;
    if (updateHyst && zValid) {
      const hyst = 0.25;
      penDown = state.lastPenDown
        ? zMm < zThreshMm + hyst * 0.5
        : zMm < zThreshMm - hyst * 0.5;
      state.lastPenDown = penDown;
    }

    state.lastGoodD = d;
    state.lastGoodLam1 = lam1;
    state.lastGoodLam2 = lam2;

    return {
      valid: true,
      xMm: x[0],
      yMm: x[1],
      zMm,
      penDown,
      zValid,
      missMm,
      fallback,
      bumpAlert,
      bumpWarning: bumpAlert,
      t: tTarget,
      d,
      dPage,
      lam1,
      lam2,
      bz: x[10],
    };
  }

  /**
   * Single tightly-coupled 11-state 3D rigid-rod IEKF step at physical time `tTarget` (Cam 2 clock).
   * Uses pre-allocated scratch buffers; when `saveForRts` is true, clones filter snapshots for RTS smoothing.
   */
  _stepIEKF(state, tTarget, s1, s2, watchdog, saveForRts = false, updateDrift = false) {
    if (!Number.isFinite(tTarget)) return null;
    const geo = this.geo;
    const { cam1, cam2, R, t, Lu, scaleMm, Lmm, A1, A2, b1, b2 } = geo;
    const du2Px = this.calib.du2Px ?? 0;

    const has1 = Boolean(s1 && s1.valid && Number.isFinite(s1.x) && Number.isFinite(s1.y) && Number.isFinite(s1.ux) && Number.isFinite(s1.uy));
    const has2 = Boolean(s2 && s2.valid && Number.isFinite(s2.x) && Number.isFinite(s2.y) && Number.isFinite(s2.ux) && Number.isFinite(s2.uy));
    if (!has1 && !has2) return null;

    // Independent raw epipolar check & camera-bump watchdog (never masked by IEKF smoothing!)
    let rawTri = null;
    let rawBar = null;
    let missMm = watchdog.lastMissMm;
    if (has1 && has2) {
      rawTri = triangulateCapRays(cam1, cam2, R, t, s1.x, s1.y, s2.x, s2.y, du2Px, s2.ux, s2.uy);
      const rawMiss = rawTri.valid ? rawTri.dMiss * scaleMm : 25.0;
      const curMiss = Number.isFinite(rawMiss) ? rawMiss : 25.0;
      missMm = curMiss;
      watchdog.lastMissMm = curMiss;
      const bothHighConf = (s1.confidence ?? 100) >= 80 && (s2.confidence ?? 100) >= 80;
      if (bothHighConf && curMiss > 2.5) {
        watchdog.badMissStreak++;
        if (watchdog.badMissStreak >= 15) watchdog.bumpWarning = true;
      } else if (curMiss <= 2.0) {
        watchdog.badMissStreak = 0;
        watchdog.bumpWarning = false;
      }
      if (rawTri.valid) {
        rawBar = intersectBarrelPlanes(cam1, cam2, R, s1.x, s1.y, s1.ux, s1.uy, s2.x, s2.y, s2.ux, s2.uy, du2Px);
      }
    }

    // Duplicate/non-advancing timestamp guard (e.g., live tick before slower camera advances)
    if (state.initialized && state.lastT !== null && tTarget - state.lastT <= 1e-4) {
      return state.lastSample
        ? { sample: { ...state.lastSample, missMm, bumpAlert: watchdog.bumpWarning, bumpWarning: watchdog.bumpWarning }, reused: true }
        : null;
    }

    // Undistort camera observations ONCE per step (applying du2Px on Cam 2 before undistortion)
    // so every analytic pinhole pixel & barrel-angle Jacobian inside the IEKF remains 100% exact.
    const obs1 = has1 ? undistortObservation(cam1, s1.x, s1.y, s1.ux, s1.uy, 0) : null;
    const obs2 = has2 ? undistortObservation(cam2, s2.x, s2.y, s2.ux, s2.uy, du2Px) : null;
    if (updateDrift && has1 && has2) {
      this._updateClockDrift(tTarget, obs1, obs2, s1, s2, missMm, watchdog);
    }

    const sc = this._ekf;
    const xPred = sc.xPred;
    const PPred = sc.PPred;
    const Fmat = sc.F;
    const Qmat = sc.Q;

    // Initialization or re-initialization after a long tracking gap (> 350 ms)
    const dtSec = state.initialized && state.lastT !== null ? (tTarget - state.lastT) / 1000 : Infinity;
    let hasBreak = false;

    if (!state.initialized || dtSec > 0.35) {
      if (!(has1 && has2 && rawTri && rawTri.valid && rawBar)) return null;
      const N0w = add3(rawTri.T, scale3(rawBar.d, Lu));
      const p0Page = this._projectNibToPage(N0w);
      const { ex, ey, np } = this.calib;
      const dPage0 = normalize3([dot3(rawBar.d, ex), dot3(rawBar.d, ey), dot3(rawBar.d, np)]);
      const [tx0, ty0] = stereoFromD(dPage0);
      const prevBz = state.initialized && Number.isFinite(state.x[10])
        ? state.x[10]
        : (Number.isFinite(state.seedBz) ? state.seedBz : 0);

      xPred.fill(0);
      xPred[0] = p0Page.xMm;
      xPred[1] = p0Page.yMm;
      xPred[2] = p0Page.zMm;
      xPred[6] = tx0;
      xPred[7] = ty0;
      xPred[10] = prevBz;
      setInitialP(PPred);
      Fmat.fill(0);
      for (let i = 0; i < STATE_DIM; i++) Fmat[i * STATE_DIM + i] = 1;
      hasBreak = true;
    } else {
      const dt = Math.max(0.001, Math.min(0.35, dtSec));
      buildTransitionFQInto(dt, Fmat, Qmat);
      for (let i = 0; i < STATE_DIM; i++) {
        let s = 0;
        const ro = i * STATE_DIM;
        for (let j = 0; j < STATE_DIM; j++) s += Fmat[ro + j] * state.x[j];
        xPred[i] = s;
      }
      matMulFlatInto(Fmat, state.P, sc.FP, STATE_DIM, STATE_DIM, STATE_DIM);
      matMulBTFlatInto(sc.FP, Fmat, PPred, STATE_DIM, STATE_DIM, STATE_DIM);
      for (let i = 0; i < STATE_DIM * STATE_DIM; i++) PPred[i] += Qmat[i];
      symmetrizeFlat(PPred, STATE_DIM);
    }

    // Coplanarity Fisher scaling when barrel planes approach parallel
    const coplanScale = has1 && has2
      ? 1 / Math.max(0.20, Math.min(1.0, (rawBar ? rawBar.sinAngle : 0.05) / 0.25))
      : 1.0;

    // 1-cam occlusion soft paper-plane constraint when previously pen-down
    const isOneCam = has1 !== has2;
    const usePlaneConstraint = isOneCam && state.lastPenDown;
    // On stereo re-acquisition right after a 1-cam fallback gap, trust both returning cameras for 3 frames (no outlier gate)
    const firstStereoBack = has1 && has2 && Boolean(state.lastSample?.fallback) && missMm < 6.0;
    if (firstStereoBack) state.reacquireGrace = 3;
    const isStereoReacquire = has1 && has2 && missMm < 6.0 && state.reacquireGrace > 0;

    // Iterated EKF (5 Gauss-Newton iterations on re-acquisition, 3 normally) with Student-t robust weighting
    const xCur = sc.xCur;
    xCur.set(xPred);
    if (firstStereoBack && rawTri && rawTri.valid && rawBar) {
      // Seed Newton linearization at direct stereo triangulation on occlusion exit to avoid wrong local basin
      const N0w = add3(rawTri.T, scale3(rawBar.d, Lu));
      const p0Page = this._projectNibToPage(N0w);
      const { ex, ey, np } = this.calib;
      const dPage0 = normalize3([dot3(rawBar.d, ex), dot3(rawBar.d, ey), dot3(rawBar.d, np)]);
      const [tx0, ty0] = stereoFromD(dPage0);
      xCur[0] = p0Page.xMm;
      xCur[1] = p0Page.yMm;
      xCur[2] = p0Page.zMm;
      xCur[6] = tx0;
      xCur[7] = ty0;
    }

    const H = sc.H;
    const rVec = sc.rVec;
    const Rdiag = sc.Rdiag;
    const HP = sc.HP;
    const S = sc.S;
    const K = sc.K;
    const yLin = sc.yLin;
    const xNext = sc.xNext;
    const hv = sc.hv;
    let finalM = 0;
    let activeCamsUsed = 0;

    const nu = 4.0;
    const maxIters = isStereoReacquire ? 5 : 3;
    const maxRows = (has1 ? 3 : 0) + (has2 ? 3 : 0) + 3;

    const quadForm5 = (h0, h1, h2, h6, h7) => {
      // Compute h^T * PPred * h for sparse row with nonzeros only at [0, 1, 2, 6, 7]
      hv[0] = h0; hv[1] = h1; hv[2] = h2; hv[3] = h6; hv[4] = h7;
      let s = 0;
      for (let a = 0; a < 5; a++) {
        const ia = QUAD_IDX[a] * STATE_DIM;
        let rowDot = 0;
        for (let b = 0; b < 5; b++) rowDot += PPred[ia + QUAD_IDX[b]] * hv[b];
        s += hv[a] * rowDot;
      }
      return Math.max(0, s);
    };

    for (let it = 0; it < maxIters; it++) {
      H.fill(0, 0, maxRows * STATE_DIM);
      let row = 0;
      let camsNow = 0;

      const dPage = dFromStereo(xCur[6], xCur[7]);
      const [ddDtx, ddDty] = dJacStereo(xCur[6], xCur[7]);
      const Tp = [xCur[0] - Lmm * dPage[0], xCur[1] - Lmm * dPage[1], xCur[2] - Lmm * dPage[2]];

      const addCameraMeas = (cam, Ac, bc, obs, conf) => {
        const Tc = add3(mul3x3Vec(Ac, Tp), bc);
        const Z = Tc[2];
        if (!(Z > 20)) return;
        const dc = mul3x3Vec(Ac, dPage);
        const ddcDtx = mul3x3Vec(Ac, ddDtx);
        const ddcDty = mul3x3Vec(Ac, ddDty);

        const invZ = 1 / Z;
        const invZ2 = invZ * invZ;
        const uHat = cam.cx + cam.f * Tc[0] * invZ;
        const vHat = cam.cy + cam.f * Tc[1] * invZ;
        const ru = obs.x - uHat;
        const rv = obs.y - vHat;

        const confScale = conf >= 80 ? 1.0 : Math.min(4.0, 80 / Math.max(20, conf));
        const sigPx = 0.65 * confScale;
        const rPxBase = sigPx * sigPx;

        // ∂u/∂Tc and ∂v/∂Tc
        const du0 = cam.f * invZ, du2 = -cam.f * Tc[0] * invZ2;
        const dv1 = cam.f * invZ, dv2 = -cam.f * Tc[1] * invZ2;

        const hu0 = du0 * Ac[0][0] + du2 * Ac[2][0];
        const hu1 = du0 * Ac[0][1] + du2 * Ac[2][1];
        const hu2 = du0 * Ac[0][2] + du2 * Ac[2][2];
        const hu6 = -Lmm * (du0 * ddcDtx[0] + du2 * ddcDtx[2]);
        const hu7 = -Lmm * (du0 * ddcDty[0] + du2 * ddcDty[2]);

        const hv0 = dv1 * Ac[1][0] + dv2 * Ac[2][0];
        const hv1 = dv1 * Ac[1][1] + dv2 * Ac[2][1];
        const hv2 = dv1 * Ac[1][2] + dv2 * Ac[2][2];
        const hv6 = -Lmm * (dv1 * ddcDtx[1] + dv2 * ddcDtx[2]);
        const hv7 = -Lmm * (dv1 * ddcDty[1] + dv2 * ddcDty[2]);

        // True Mahalanobis innovation variance S = H P_pred H^T + R (never rejects a returning camera after occlusion!)
        const sU = quadForm5(hu0, hu1, hu2, hu6, hu7) + rPxBase;
        const sV = quadForm5(hv0, hv1, hv2, hv6, hv7) + rPxBase;
        const eCap2 = (ru * ru) / sU + (rv * rv) / sV;
        const wCap = (!isStereoReacquire && eCap2 > 6.0) ? Math.max(1e-4, (nu + 2) / (nu + eCap2)) : 1.0;
        const rCap = rPxBase / wCap;

        // Row u
        const ruOff = row * STATE_DIM;
        H[ruOff + 0] = hu0; H[ruOff + 1] = hu1; H[ruOff + 2] = hu2; H[ruOff + 6] = hu6; H[ruOff + 7] = hu7;
        rVec[row] = ru;
        Rdiag[row] = rCap;
        row++;

        // Row v
        const rvOff = row * STATE_DIM;
        H[rvOff + 0] = hv0; H[rvOff + 1] = hv1; H[rvOff + 2] = hv2; H[rvOff + 6] = hv6; H[rvOff + 7] = hv7;
        rVec[row] = rv;
        Rdiag[row] = rCap;
        row++;

        // Exact projective barrel angle theta_hat = atan2(a, b)
        const a = dc[0] * Z - Tc[0] * dc[2];
        const b = dc[1] * Z - Tc[1] * dc[2];
        const r2 = a * a + b * b;
        const rNorm = Math.sqrt(r2);
        if (rNorm > 1e-4) {
          const sHat = a / rNorm;
          const cHat = b / rNorm;
          const rTh = Math.atan2(obs.ux * cHat - obs.uy * sHat, obs.ux * sHat + obs.uy * cHat);

          // Fisher foreshortening + barrel-plane coplanarity weighting
          const foreshort = Math.max(0.25, Math.min(1.0, rNorm / (0.65 * Z)));
          const sigAng = ((0.25 * DEG) * confScale * coplanScale) / foreshort;
          const rAngBase = sigAng * sigAng;

          const invR2 = 1 / r2;
          const dThDT = [(-b * dc[2]) * invR2, (a * dc[2]) * invR2, (b * dc[0] - a * dc[1]) * invR2];
          const dThDD = [(b * Z) * invR2, (-a * Z) * invR2, (-b * Tc[0] + a * Tc[1]) * invR2];

          const ht0 = dThDT[0] * Ac[0][0] + dThDT[1] * Ac[1][0] + dThDT[2] * Ac[2][0];
          const ht1 = dThDT[0] * Ac[0][1] + dThDT[1] * Ac[1][1] + dThDT[2] * Ac[2][1];
          const ht2 = dThDT[0] * Ac[0][2] + dThDT[1] * Ac[1][2] + dThDT[2] * Ac[2][2];
          const ht6 =
            (dThDD[0] - Lmm * dThDT[0]) * ddcDtx[0] +
            (dThDD[1] - Lmm * dThDT[1]) * ddcDtx[1] +
            (dThDD[2] - Lmm * dThDT[2]) * ddcDtx[2];
          const ht7 =
            (dThDD[0] - Lmm * dThDT[0]) * ddcDty[0] +
            (dThDD[1] - Lmm * dThDT[1]) * ddcDty[1] +
            (dThDD[2] - Lmm * dThDT[2]) * ddcDty[2];

          const sTh = quadForm5(ht0, ht1, ht2, ht6, ht7) + rAngBase;
          const eAng2 = (rTh * rTh) / sTh;
          const wAng = (!isStereoReacquire && eAng2 > 5.0) ? Math.max(1e-4, (nu + 1) / (nu + eAng2)) : 1.0;
          const rAng = rAngBase / wAng;

          const rtOff = row * STATE_DIM;
          H[rtOff + 0] = ht0; H[rtOff + 1] = ht1; H[rtOff + 2] = ht2; H[rtOff + 6] = ht6; H[rtOff + 7] = ht7;
          rVec[row] = rTh;
          Rdiag[row] = rAng;
          row++;
        }
        camsNow++;
      };

      if (has1) addCameraMeas(cam1, A1, b1, obs1, s1.confidence ?? 100);
      if (has2) addCameraMeas(cam2, A2, b2, obs2, s2.confidence ?? 100);

      if (usePlaneConstraint) {
        // Soft paper-plane pseudo-measurement (Nz - bz ≈ 0, sigma = 0.8 mm) during 1-cam occlusion
        H[row * STATE_DIM + 2] = 1.0;
        rVec[row] = xCur[10] - xCur[2];
        Rdiag[row] = 0.8 * 0.8;
        row++;
      } else if (!isOneCam && xCur[2] < xCur[10] && (isStereoReacquire || xCur[10] - xCur[2] < 1.0)) {
        // Physical solid-desk non-penetration for sub-mm stereo noise & occlusion re-acquisition
        // (never pulls bz down via H[10], and steps aside when paper tilts > 1 mm below bz so XY never shears!)
        H[row * STATE_DIM + 2] = 1.0;
        rVec[row] = xCur[10] - xCur[2];
        Rdiag[row] = 0.25 * 0.25;
        row++;
      }

      if (isOneCam && state.hasMeanTilt) {
        // Soft writer grip-lean prior (sigma = 0.088 stereographic ≈ 10°) breaks the 1-camera
        // ray-depth / mirrored-tilt ghost ambiguity across all random seeds without blocking real strokes!
        const rTilt = 0.088 * 0.088;
        H[row * STATE_DIM + 6] = 1.0;
        rVec[row] = state.meanTx - xCur[6];
        Rdiag[row] = rTilt;
        row++;
        H[row * STATE_DIM + 7] = 1.0;
        rVec[row] = state.meanTy - xCur[7];
        Rdiag[row] = rTilt;
        row++;
      }

      if (row === 0) break;
      const m = row;
      matMulFlatInto(H, PPred, HP, m, STATE_DIM, STATE_DIM);
      matMulBTFlatInto(HP, H, S, m, STATE_DIM, m);
      for (let i = 0; i < m; i++) S[i * m + i] += Rdiag[i];

      const Kt = solveMultiRHSInto(S, HP, m, STATE_DIM, sc.solveM, sc.Kt);
      if (!Kt) break;

      // K = Kt^T (STATE_DIM x m)
      for (let i = 0; i < STATE_DIM; i++) {
        const ko = i * m;
        for (let j = 0; j < m; j++) K[ko + j] = Kt[j * STATE_DIM + i];
      }

      // Shifted IEKF innovation yLin = r + H * (xCur - xPred)
      for (let i = 0; i < m; i++) {
        let corr = 0;
        const ho = i * STATE_DIM;
        for (let j = 0; j < STATE_DIM; j++) corr += H[ho + j] * (xCur[j] - xPred[j]);
        yLin[i] = rVec[i] + corr;
      }

      let diffSq = 0;
      let nextFinite = true;
      for (let i = 0; i < STATE_DIM; i++) {
        let dx = 0;
        const ko = i * m;
        for (let j = 0; j < m; j++) dx += K[ko + j] * yLin[j];
        const v = xPred[i] + dx;
        if (!Number.isFinite(v)) { nextFinite = false; break; }
        xNext[i] = v;
        const d = v - xCur[i];
        diffSq += d * d;
      }
      if (!nextFinite) break;

      // Keep stereographic lean within physically valid bounds (< ~150° from down)
      const leanR = Math.hypot(xNext[6], xNext[7]);
      if (leanR > 4.0) {
        xNext[6] *= 4.0 / leanR;
        xNext[7] *= 4.0 / leanR;
      }
      xNext[10] = Math.max(-6.0, Math.min(6.0, xNext[10]));

      xCur.set(xNext);
      const mDim = m * STATE_DIM;
      for (let i = 0; i < mDim; i++) { sc.finalH[i] = H[i]; sc.finalK[i] = K[i]; }
      for (let i = 0; i < m; i++) sc.finalR[i] = Rdiag[i];
      finalM = m;
      activeCamsUsed = camsNow;
      if (Math.sqrt(diffSq) < 1e-4) break;
    }

    // Joseph-form covariance update for guaranteed symmetry & positive-definiteness
    const PUpd = sc.PUpd;
    if (finalM > 0) {
      const IKH = sc.IKH;
      IKH.fill(0);
      for (let i = 0; i < STATE_DIM; i++) IKH[i * STATE_DIM + i] = 1;
      for (let i = 0; i < STATE_DIM; i++) {
        const ko = i * finalM, io = i * STATE_DIM;
        for (let j = 0; j < STATE_DIM; j++) {
          let s = 0;
          for (let p = 0; p < finalM; p++) s += sc.finalK[ko + p] * sc.finalH[p * STATE_DIM + j];
          IKH[io + j] -= s;
        }
      }
      matMulFlatInto(IKH, PPred, sc.tmpP, STATE_DIM, STATE_DIM, STATE_DIM);
      matMulBTFlatInto(sc.tmpP, IKH, PUpd, STATE_DIM, STATE_DIM, STATE_DIM);
      // Add K * diag(R) * K^T
      for (let i = 0; i < STATE_DIM; i++) {
        const ki = i * finalM;
        for (let j = i; j < STATE_DIM; j++) {
          const kj = j * finalM;
          let s = 0;
          for (let p = 0; p < finalM; p++) s += sc.finalK[ki + p] * sc.finalR[p] * sc.finalK[kj + p];
          PUpd[i * STATE_DIM + j] += s;
          if (i !== j) PUpd[j * STATE_DIM + i] += s;
        }
      }
      symmetrizeFlat(PUpd, STATE_DIM);
    } else {
      PUpd.set(PPred);
    }

    // Non-finite state/covariance guard: cleanly reject & reset so state.x/P can never be poisoned permanently!
    let finiteOk = true;
    for (let i = 0; i < STATE_DIM; i++) {
      if (!Number.isFinite(xCur[i])) { finiteOk = false; break; }
    }
    if (finiteOk) {
      for (let i = 0; i < STATE_DIM * STATE_DIM; i++) {
        if (!Number.isFinite(PUpd[i])) { finiteOk = false; break; }
      }
    }
    if (!finiteOk) {
      state.initialized = false;
      state.x.fill(0);
      setInitialP(state.P);
      state.lastT = null;
      state.lastSample = null;
      state.reacquireGrace = 0;
      return null;
    }

    const fallback = activeCamsUsed < 2;
    const zValid = !fallback;

    // Online paper Z-drift `bz` update:
    //  - Inside symmetric contact band |dz| < 0.85 mm: symmetric sigma avoids one-sided noise bias.
    //  - Strongly below desk (-3.5 < dz <= -0.85 mm): nib cannot penetrate desk, pull bz down promptly.
    //  - Sustained elevated floor (dz >= 0.85 mm for 24 consecutive moving low-|vz| frames): snap bz up.
    if (zValid && missMm <= 2.5 && !watchdog.bumpWarning) {
      const dz = xCur[2] - xCur[10];
      const latSpeed = Math.hypot(xCur[3], xCur[4]);
      const bandMm = 0.85;
      if (Math.abs(xCur[5]) < 12.0 && latSpeed > 8.0 && Math.abs(dz) < bandMm) {
        const sigBz = 2.2;
        const rBz = sigBz * sigBz;
        const pBz = PUpd[10 * STATE_DIM + 10];
        const kBz = pBz / (pBz + rBz);
        xCur[10] = Math.max(-6.0, Math.min(6.0, xCur[10] + kBz * dz));
        PUpd[10 * STATE_DIM + 10] = Math.max(1e-6, (1 - kBz) * pBz);
        state.highDzStreak = 0;
        state.highDzMin = Infinity;
      } else if (Math.abs(xCur[5]) < 12.0 && latSpeed > 8.0 && dz <= -bandMm && dz > -5.0) {
        const sigLow = 1.1;
        const rLow = sigLow * sigLow;
        const pBz = Math.max(PUpd[10 * STATE_DIM + 10], 0.35);
        const kBz = pBz / (pBz + rLow);
        xCur[10] = Math.max(-6.0, Math.min(6.0, xCur[10] + kBz * dz));
        PUpd[10 * STATE_DIM + 10] = Math.max(1e-6, (1 - kBz) * pBz);
        state.highDzStreak = 0;
        state.highDzMin = Infinity;
      } else if (Math.abs(xCur[5]) < 12.0 && latSpeed > 8.0 && dz >= bandMm && dz < 5.0) {
        state.highDzStreak++;
        if (dz < state.highDzMin) state.highDzMin = dz;
        if (state.highDzStreak >= 24) {
          const floorDz = state.highDzMin;
          xCur[10] = Math.max(-6.0, Math.min(6.0, xCur[10] + 0.85 * floorDz));
          PUpd[10 * STATE_DIM + 10] = Math.min(PUpd[10 * STATE_DIM + 10], 0.15);
          state.highDzStreak = 0;
          state.highDzMin = Infinity;
        }
      } else if (dz < bandMm) {
        state.highDzStreak = 0;
        state.highDzMin = Infinity;
      }
      // Track writer's natural stereo-verified barrel lean for 1-cam occlusion branch disambiguation
      const aTilt = state.hasMeanTilt ? 0.08 : 1.0;
      state.meanTx += aTilt * (xCur[6] - state.meanTx);
      state.meanTy += aTilt * (xCur[7] - state.meanTy);
      state.hasMeanTilt = true;
    }
    if (zValid && state.reacquireGrace > 0) state.reacquireGrace--;

    state.initialized = true;
    state.x.set(xCur);
    state.P.set(PUpd);
    state.lastT = tTarget;

    const sample = this._formatStateOutput(state.x, state, {
      tTarget,
      zValid,
      fallback,
      missMm,
      bumpAlert: watchdog.bumpWarning,
      updateHyst: true,
    });
    state.lastSample = sample;

    if (!saveForRts) {
      return { sample, hasBreak };
    }
    return {
      sample,
      xPred: xPred.slice(),
      PPred: PPred.slice(),
      F: Fmat.slice(),
      xFilt: state.x.slice(),
      PFilt: state.P.slice(),
      hasBreak,
    };
  }

  /**
   * Reconstruct metric 3D nib pose at physical timestamp `tTarget` (in Cam 2's clock) using arbitrary
   * stream buffers (defaults to live ring buffers; pass full recorded streams for offline replay!).
   */
  reconstructAt(tTarget, stream1 = this.buf1, stream2 = this.buf2, skipReused = false) {
    if (!this.calib || !this.geo) return null;
    const dt0Ms = this.dt0Ms;
    const { rs1, rs2 } = this.geo;
    const s1 = resampleStreamAt(stream1, tTarget - dt0Ms, 120, rs1);
    const s2 = resampleStreamAt(stream2, tTarget, 120, rs2);

    const step = this._stepIEKF(this._live, tTarget, s1, s2, this, false, true);
    this.bumpAlert = this.bumpWarning;
    if (!step || (skipReused && step.reused)) return null;
    this.lastGoodD = this._live.lastGoodD;
    this.lastGoodLam1 = this._live.lastGoodLam1;
    this.lastGoodLam2 = this._live.lastGoodLam2;
    this.lastGoodT = tTarget;
    this.lastPenDown = this._live.lastPenDown;
    return step.sample;
  }

  /**
   * Live tick helper: computes the latest physical query timestamp valid in BOTH camera streams
   * (handling positive, zero, AND negative `dt0Ms` as well as rolling-shutter cap timestamps,
   * immediately advancing on the healthy camera if either camera explicitly reports `{ valid: false }`,
   * and returning `null` instead of duplicate reused samples).
   */
  reconstructLatest() {
    if (!this.calib || !this.geo) return null;
    const dt0Ms = this.dt0Ms;
    const { cam1, cam2, tRead1Ms, tRead2Ms } = this.geo;

    const last1 = this.buf1.length ? this.buf1[this.buf1.length - 1] : null;
    const last2 = this.buf2.length ? this.buf2[this.buf2.length - 1] : null;
    const last1Valid = Boolean(last1 && last1.valid);
    const last2Valid = Boolean(last2 && last2.valid);
    if (!last1Valid && !last2Valid) return null;

    const tLast1 = last1Valid ? rowCapTimestamp(last1.t, last1.y, cam1.h, tRead1Ms) + dt0Ms : null;
    const tLast2 = last2Valid ? rowCapTimestamp(last2.t, last2.y, cam2.h, tRead2Ms) : null;

    let tOverlap;
    if (last1Valid && last2Valid) {
      // Overlap upper bound in Cam 2's clock — handles positive, zero, and negative dt0Ms cleanly
      if (Math.abs(tLast2 - tLast1) <= 120) {
        tOverlap = Math.min(tLast2, tLast1);
      } else {
        // One camera stalled > 120 ms -> advance on the fresher camera for 1-cam fallback
        tOverlap = Math.max(tLast2, tLast1);
      }
    } else if (last2Valid) {
      // Cam 1 explicitly reported { valid: false } (or empty) -> immediately advance on Cam 2 (no 120 ms stall!)
      tOverlap = tLast2;
    } else {
      // Cam 2 explicitly reported { valid: false } (or empty) -> immediately advance on Cam 1 (no 120 ms stall!)
      tOverlap = tLast1;
    }

    let tQuery = tOverlap;
    if (this._live.initialized && this._live.lastT !== null) {
      const prevT = this._live.lastT;
      if (tOverlap <= prevT + 1e-4) return null;
      // When Cam 2 runs faster than Cam 1 and lags behind in overlap (e.g. negative dt0Ms),
      // emit the next unprocessed Cam 2 frame <= tOverlap instead of skipping frames then returning reused duplicates.
      if (last1Valid && last2Valid) {
        const minCatchupT = tOverlap - 45;
        for (let i = this.buf2.length - 1; i >= 0; i--) {
          const s = this.buf2[i];
          if (!s.valid) continue;
          const ts = rowCapTimestamp(s.t, s.y, cam2.h, tRead2Ms);
          if (ts <= prevT + 4 || ts < minCatchupT) break;
          if (ts <= tOverlap) tQuery = ts;
        }
      }
    }

    return this.reconstructAt(tQuery, this.buf1, this.buf2, true);
  }

  /**
   * Post-recording exact offline reconstruction over complete raw dual streams:
   *   1. Forward tightly-coupled 11-state 3D rigid-rod IEKF (with RS row-timing + barrel de-skew)
   *   2. Exact backward Rauch-Tung-Striebel (RTS) smoother:
   *        G_k = P_{k|k} F_k^T P_{k+1|k}^{-1}
   *        x_{k|N} = x_{k|k} + G_k (x_{k+1|N} - x_{k+1|k})
   *      bridging 1-camera occlusion gaps smoothly from both sides with zero phase lag!
   *   3. Metric pen-up/down hysteresis using drift-compensated `zMm = Nz - bz`.
   */
  reconstructSeries(stream1, stream2) {
    if (!this.calib || !this.geo || stream2.length < 4) return [];
    const dt0Ms = this.dt0Ms;
    const { cam1, cam2, rs1, rs2, tRead1Ms, tRead2Ms } = this.geo;

    // Build Cam-2 timeline and splice valid Cam-1 physical timestamps across > 45 ms Cam-2
    // frame-drop gaps (and leading/trailing valid Cam-1 beyond Cam-2) so 1-cam RTS preserves
    // Cam-1 strokes across Continuity Camera delivery hiccups!
    const cam1Times = [];
    for (let j = 0; j < stream1.length; j++) {
      const s1Raw = stream1[j];
      if (!s1Raw?.valid) continue;
      const t1 = rowCapTimestamp(s1Raw.t, s1Raw.y, cam1.h, tRead1Ms) + dt0Ms;
      if (Number.isFinite(t1)) cam1Times.push(t1);
    }
    if (cam1Times.length > 1) cam1Times.sort((a, b) => a - b);

    const timeline = [];
    let c1Ptr = 0;
    const pushCam1Range = (tLo, tHi) => {
      while (c1Ptr < cam1Times.length && cam1Times[c1Ptr] <= tLo) c1Ptr++;
      while (c1Ptr < cam1Times.length && cam1Times[c1Ptr] < tHi) {
        timeline.push({ tTarget: cam1Times[c1Ptr], s2Raw: null, srcIdx: -1 });
        c1Ptr++;
      }
    };

    let prevT2 = null;
    for (let i = 0; i < stream2.length; i++) {
      const s2Raw = stream2[i];
      const t2 = s2Raw.valid ? rowCapTimestamp(s2Raw.t, s2Raw.y, cam2.h, tRead2Ms) : s2Raw.t;
      if (prevT2 === null) {
        // Leading valid Cam-1 frames strictly before Cam-2 starts
        pushCam1Range(-Infinity, t2 - 20);
      } else if (t2 - prevT2 > 45) {
        // Internal Cam-2 delivery gap > 45 ms: splice valid Cam-1 frames in (prevT2 + 20, t2 - 20)
        pushCam1Range(prevT2 + 20, t2 - 20);
      }
      timeline.push({ tTarget: t2, s2Raw, srcIdx: i });
      prevT2 = t2;
    }
    if (prevT2 !== null) {
      // Trailing valid Cam-1 frames strictly after Cam-2 ends
      pushCam1Range(prevT2 + 20, Infinity);
    }

    const localState = this._createFilterState();
    const localWatchdog = { badMissStreak: 0, bumpWarning: false, lastMissMm: 0 };
    const steps = [];

    // Pre-seed paper Z-offset `bz0` from the lower contact floor of stereo-valid low-|vz| frames
    // so even a +-2 mm full-page plane tilt starts centered on paper before the first IEKF step.
    {
      const { R, t, Lu, scaleMm } = this.geo;
      const du2Px = this.calib.du2Px ?? 0;
      const rawPts = [];
      for (let k = 0; k < timeline.length; k++) {
        const { tTarget, s2Raw } = timeline[k];
        if (!s2Raw || !s2Raw.valid) continue;
        const s1 = resampleStreamAt(stream1, tTarget - dt0Ms, 120, rs1);
        const s2 = resampleStreamAt(stream2, tTarget, 120, rs2);
        if (!s1 || !s1.valid || !s2 || !s2.valid) continue;
        const tri = triangulateCapRays(cam1, cam2, R, t, s1.x, s1.y, s2.x, s2.y, du2Px, s2.ux, s2.uy);
        if (!tri.valid || tri.dMiss * scaleMm > 2.5) continue;
        const bar = intersectBarrelPlanes(cam1, cam2, R, s1.x, s1.y, s1.ux, s1.uy, s2.x, s2.y, s2.ux, s2.uy, du2Px);
        if (!bar) continue;
        const nib = add3(tri.T, scale3(bar.d, Lu));
        const pPage = this._projectNibToPage(nib);
        if (Number.isFinite(pPage.zMm)) rawPts.push({ t: tTarget, z: pPage.zMm });
      }
      if (rawPts.length >= 12) {
        const lowVz = [];
        for (let i = 0; i < rawPts.length; i++) {
          let vz = 0;
          if (i > 0 && i < rawPts.length - 1) {
            const dt = (rawPts[i + 1].t - rawPts[i - 1].t) / 1000;
            if (dt > 0.002) vz = Math.abs((rawPts[i + 1].z - rawPts[i - 1].z) / dt);
          } else if (i > 0) {
            const dt = (rawPts[i].t - rawPts[i - 1].t) / 1000;
            if (dt > 0.002) vz = Math.abs((rawPts[i].z - rawPts[i - 1].z) / dt);
          }
          if (vz < 18.0) lowVz.push(rawPts[i].z);
        }
        const zPool = lowVz.length >= 12 ? lowVz : rawPts.map((p) => p.z);
        zPool.sort((a, b) => a - b);
        const idx25 = Math.max(0, Math.min(zPool.length - 1, Math.floor((zPool.length - 1) * 0.25)));
        const bz0 = Math.max(-5.0, Math.min(5.0, zPool[idx25]));
        // Only shift bz0 away from 0 when a genuine plane offset (> 0.55 mm) exists,
        // avoiding lower-tail bias on already-centered calibrated desks.
        if (Math.abs(bz0) >= 0.55) {
          localState.seedBz = bz0;
          localState.x[10] = bz0;
        }
      }
    }

    for (let k = 0; k < timeline.length; k++) {
      const { tTarget, s2Raw, srcIdx } = timeline[k];
      const s1 = resampleStreamAt(stream1, tTarget - dt0Ms, 120, rs1);
      const s2 = s2Raw && s2Raw.valid ? resampleStreamAt(stream2, tTarget, 120, rs2) : null;
      const step = this._stepIEKF(localState, tTarget, s1, s2, localWatchdog, true, false);
      if (step && !step.reused && step.sample && step.sample.valid) {
        steps.push({ ...step, _srcIdx: srcIdx });
      }
    }

    const N = steps.length;
    if (N === 0) return [];

    // Exact backward Rauch-Tung-Striebel (RTS) pass (state-only: PSmooth is unused so skipped!)
    const xSmooth = new Array(N);
    xSmooth[N - 1] = steps[N - 1].xFilt;
    const fpBuf = new Float64Array(STATE_DIM * STATE_DIM);
    const mBuf = new Float64Array(STATE_DIM * STATE_DIM);
    const gtBuf = new Float64Array(STATE_DIM * STATE_DIM);
    const dxBuf = new Float64Array(STATE_DIM);

    for (let k = N - 2; k >= 0; k--) {
      const cur = steps[k];
      const nxt = steps[k + 1];
      if (nxt.hasBreak) {
        xSmooth[k] = cur.xFilt;
        continue;
      }

      // Solve P_{k+1|k} * G_k^T = F_k * P_{k|k} -> G_k[i, j] = Gt[j, i]
      matMulFlatInto(nxt.F, cur.PFilt, fpBuf, STATE_DIM, STATE_DIM, STATE_DIM);
      const Gt = solveMultiRHSInto(nxt.PPred, fpBuf, STATE_DIM, STATE_DIM, mBuf, gtBuf);
      if (!Gt) {
        xSmooth[k] = cur.xFilt;
        continue;
      }

      // x_{k|N} = x_{k|k} + G_k * (x_{k+1|N} - x_{k+1|k})
      for (let i = 0; i < STATE_DIM; i++) dxBuf[i] = xSmooth[k + 1][i] - nxt.xPred[i];
      const xs = new Float64Array(STATE_DIM);
      for (let i = 0; i < STATE_DIM; i++) {
        let sum = cur.xFilt[i];
        for (let j = 0; j < STATE_DIM; j++) sum += Gt[j * STATE_DIM + i] * dxBuf[j];
        xs[i] = sum;
      }
      const leanR = Math.hypot(xs[6], xs[7]);
      if (leanR > 4.0) {
        xs[6] *= 4.0 / leanR;
        xs[7] *= 4.0 / leanR;
      }
      xs[10] = Math.max(-6.0, Math.min(6.0, xs[10]));
      xSmooth[k] = xs;
    }

    // Format smoothed trajectory with clean forward pen-up/down hysteresis
    const outState = this._createFilterState();
    const out = new Array(N);
    for (let k = 0; k < N; k++) {
      const s = steps[k].sample;
      const formatted = this._formatStateOutput(xSmooth[k], outState, {
        tTarget: s.t,
        zValid: s.zValid,
        fallback: s.fallback,
        missMm: s.missMm,
        bumpAlert: s.bumpAlert,
        updateHyst: true,
      });
      out[k] = { ...formatted, _srcIdx: steps[k]._srcIdx };
    }
    return out;
  }

  /**
   * Compute 1D epipolar geometry & optional 25-step depth-ray probes in `targetCam` (1 or 2) from
   * the peer camera's current valid sample. Strictly clipped above `targetBlindfoldRatio * H`
   * and shifted by `du2Px` so probes land directly on the target tracker's click point!
   * Pass `opts = { needProbes: false }` when locked (`lostFrames === 0`) to compute ONLY the cheap 3-float line.
   *
   * Returns `{ line: [a, b, c], probes: [{ x, y, thetaRad }] | null, thetaHatRad, du2Px }` or `null`.
   */
  getEpipolarPrior(targetCam, peerSample, targetBlindfoldRatio = 0.90, opts = {}) {
    if (!this.calib || !this.geo || !peerSample || !peerSample.valid) return null;
    if (targetCam !== 1 && targetCam !== 2) return null;

    const { R, du2Px = 0, np } = this.calib;
    const { cam1, cam2, scaleMm, Lmm, p0Mm, tMm, O2Mm, F } = this.geo;
    if (!F) return null;

    const needProbes = opts?.needProbes !== false;
    const hasDist1 = Boolean(cam1.k1 || cam1.k2);
    const hasDist2 = Boolean(cam2.k1 || cam2.k2);
    const lineFromPoints = (pA, pB) => {
      if (!pA || !pB) return null;
      const a0 = pA[1] - pB[1];
      const b0 = pB[0] - pA[0];
      const c0 = pA[0] * pB[1] - pB[0] * pA[1];
      const ln = Math.hypot(a0, b0);
      return ln > 1e-9 ? [a0 / ln, b0 / ln, c0 / ln] : null;
    };

    // Fast path when only the 3-float epipolar line is needed (e.g. lostFrames === 0)
    if (!needProbes) {
      if (targetCam === 1) {
        const x2c = peerSample.x + du2Px * peerSample.ux;
        const y2c = peerSample.y + du2Px * peerSample.uy;
        let line = null;
        if (hasDist1) {
          const dPrior = this.lastGoodD || scale3(np, -1);
          const v2 = mul3x3TVec(R, pixelToRay(cam2, x2c, y2c));
          const fallbackDepth = Math.max(150, norm3(sub3(sub3(p0Mm, scale3(dPrior, Lmm * 0.8)), O2Mm)));
          const lastDepthMm = this.lastGoodLam2 && this.lastGoodLam2 > 1e-4 ? this.lastGoodLam2 * scaleMm : fallbackDepth;
          const pA = projectPoint(cam1, add3(O2Mm, scale3(v2, Math.max(80, lastDepthMm - 30))));
          const pB = projectPoint(cam1, add3(O2Mm, scale3(v2, Math.max(110, lastDepthMm + 30))));
          line = lineFromPoints(pA, pB);
        }
        if (!line) {
          const [x2u, y2u] = undistortPixel(cam2, x2c, y2c);
          const l1 = mul3x3TVec(F, [x2u, y2u, 1]);
          const ln = Math.hypot(l1[0], l1[1]);
          if (!(ln > 1e-12)) return null;
          line = [l1[0] / ln, l1[1] / ln, l1[2] / ln];
        }
        return { line, probes: null, thetaHatRad: 0, du2Px };
      } else {
        let thetaCenter = 0;
        let line = null;
        const dPrior = this.lastGoodD || scale3(np, -1);
        const v1 = (hasDist2 || Math.abs(du2Px) > 1e-6) ? pixelToRay(cam1, peerSample.x, peerSample.y) : null;
        const fallbackDepth = Math.max(150, norm3(sub3(p0Mm, scale3(dPrior, Lmm * 0.8))));
        const lastDepthMm = this.lastGoodLam1 && this.lastGoodLam1 > 1e-4 ? this.lastGoodLam1 * scaleMm : fallbackDepth;
        if (Math.abs(du2Px) > 1e-6) {
          const d2 = mul3x3Vec(R, dPrior);
          const P2mid = add3(mul3x3Vec(R, scale3(v1, lastDepthMm)), tMm);
          if (P2mid[2] > 20) {
            if (hasDist2) {
              const p0 = projectPoint(cam2, P2mid);
              const p1 = projectPoint(cam2, add3(P2mid, scale3(d2, 20)));
              if (p0 && p1) thetaCenter = Math.atan2(p1[0] - p0[0], p1[1] - p0[1]);
            } else {
              thetaCenter = Math.atan2(d2[0] * P2mid[2] - P2mid[0] * d2[2], d2[1] * P2mid[2] - P2mid[1] * d2[2]);
            }
          }
        }
        if (hasDist2) {
          const pA = projectPoint(cam2, add3(mul3x3Vec(R, scale3(v1, Math.max(80, lastDepthMm - 30))), tMm));
          const pB = projectPoint(cam2, add3(mul3x3Vec(R, scale3(v1, Math.max(110, lastDepthMm + 30))), tMm));
          line = lineFromPoints(pA, pB);
        }
        if (!line) {
          const [x1u, y1u] = undistortPixel(cam1, peerSample.x, peerSample.y);
          const l2 = mul3x3Vec(F, [x1u, y1u, 1]);
          const ln = Math.hypot(l2[0], l2[1]);
          if (!(ln > 1e-12)) return null;
          line = [l2[0] / ln, l2[1] / ln, l2[2] / ln];
        }
        const c = line[2] + du2Px * (line[0] * Math.sin(thetaCenter) + line[1] * Math.cos(thetaCenter));
        return { line: [line[0], line[1], c], probes: null, thetaHatRad: thetaCenter, du2Px };
      }
    }

    const targetCamObj = targetCam === 1 ? cam1 : cam2;
    const yMax = Math.max(4, Math.min(targetCamObj.h - 2, targetBlindfoldRatio * targetCamObj.h));
    const stepPx = 40;

    // Expected 3D barrel direction projected onto the peer camera's current barrel plane
    const dPrior = this.lastGoodD || scale3(np, -1);
    let dProj = dPrior;

    const probes = [];
    let thetaCenter = 0;
    let line = null;

    if (targetCam === 2) {
      // Peer is Cam 1 -> project depth ray into Cam 2
      const v1 = pixelToRay(cam1, peerSample.x, peerSample.y);
      const q1 = pixelToRay(cam1, peerSample.x + stepPx * peerSample.ux, peerSample.y + stepPx * peerSample.uy);
      const n1Raw = cross3(v1, q1);
      if (norm3(n1Raw) > 1e-8) {
        const n1 = normalize3(n1Raw);
        const proj = sub3(dPrior, scale3(n1, dot3(dPrior, n1)));
        if (norm3(proj) > 1e-5) {
          dProj = normalize3(proj);
          if (dot3(dProj, sub3(q1, v1)) < 0) dProj = scale3(dProj, -1);
        }
      }
      const d2 = mul3x3Vec(R, dProj);

      const fallbackDepth = Math.max(150, norm3(sub3(p0Mm, scale3(dProj, Lmm * 0.8))));
      const lastDepthMm = this.lastGoodLam1 && this.lastGoodLam1 > 1e-4 ? this.lastGoodLam1 * scaleMm : fallbackDepth;
      const steps = 31;

      // Center probe angle at lastDepthMm
      const P2mid = add3(mul3x3Vec(R, scale3(v1, lastDepthMm)), tMm);
      if (P2mid[2] > 20) {
        if (hasDist2) {
          const p0 = projectPoint(cam2, P2mid);
          const p1 = projectPoint(cam2, add3(P2mid, scale3(d2, 20)));
          if (p0 && p1) thetaCenter = Math.atan2(p1[0] - p0[0], p1[1] - p0[1]);
        } else {
          const am = d2[0] * P2mid[2] - P2mid[0] * d2[2];
          const bm = d2[1] * P2mid[2] - P2mid[1] * d2[2];
          thetaCenter = Math.atan2(am, bm);
        }
      }

      for (let k = 0; k < steps; k++) {
        const u = (2 * k) / (steps - 1) - 1;
        // Dense around lastDepthMm (~2.0 mm center step) while covering full ±120 mm carriage-return range
        const offsetMm = 120 * (0.24 * u + 0.76 * u * u * u);
        const lamMm = Math.max(80, lastDepthMm + offsetMm);
        const Pw = scale3(v1, lamMm);
        const P2 = add3(mul3x3Vec(R, Pw), tMm);
        if (P2[2] <= 20) continue;
        const pCap2 = projectPoint(cam2, P2);
        if (!pCap2) continue;
        let thetaRad;
        if (hasDist2) {
          const pMid2 = projectPoint(cam2, add3(P2, scale3(d2, 20)));
          thetaRad = pMid2 ? Math.atan2(pMid2[0] - pCap2[0], pMid2[1] - pCap2[1]) : thetaCenter;
        } else {
          const a = d2[0] * P2[2] - P2[0] * d2[2];
          const b = d2[1] * P2[2] - P2[1] * d2[2];
          thetaRad = Math.atan2(a, b);
        }
        // Cam 2 tracker tracks p_obs2 = p_cap2 - du2Px * u2
        const x = pCap2[0] - du2Px * Math.sin(thetaRad);
        const y = pCap2[1] - du2Px * Math.cos(thetaRad);
        if (x >= 2 && x < cam2.w - 2 && y >= 2 && y < yMax) {
          probes.push({ x, y, thetaRad });
        }
      }

      if (hasDist2) {
        const pA = projectPoint(cam2, add3(mul3x3Vec(R, scale3(v1, Math.max(80, lastDepthMm - 30))), tMm));
        const pB = projectPoint(cam2, add3(mul3x3Vec(R, scale3(v1, Math.max(110, lastDepthMm + 30))), tMm));
        line = lineFromPoints(pA, pB);
      }
      if (!line) {
        const [x1u, y1u] = undistortPixel(cam1, peerSample.x, peerSample.y);
        const l2 = mul3x3Vec(F, [x1u, y1u, 1]);
        const ln = Math.hypot(l2[0], l2[1]);
        if (ln > 1e-12) line = [l2[0] / ln, l2[1] / ln, l2[2] / ln];
      }
      if (line) {
        // Shift line constant so |a*x_obs2 + b*y_obs2 + c| = 0 at Cam 2's tracked click point!
        const c = line[2] + du2Px * (line[0] * Math.sin(thetaCenter) + line[1] * Math.cos(thetaCenter));
        line = [line[0], line[1], c];
      }
    } else {
      // Peer is Cam 2 -> apply +du2Px to get true cap pixel, then project depth ray into Cam 1
      const x2c = peerSample.x + du2Px * peerSample.ux;
      const y2c = peerSample.y + du2Px * peerSample.uy;
      const v2 = mul3x3TVec(R, pixelToRay(cam2, x2c, y2c));
      const q2 = mul3x3TVec(R, pixelToRay(cam2, x2c + stepPx * peerSample.ux, y2c + stepPx * peerSample.uy));
      const n2Raw = cross3(v2, q2);
      if (norm3(n2Raw) > 1e-8) {
        const n2 = normalize3(n2Raw);
        const proj = sub3(dPrior, scale3(n2, dot3(dPrior, n2)));
        if (norm3(proj) > 1e-5) {
          dProj = normalize3(proj);
          if (dot3(dProj, sub3(q2, v2)) < 0) dProj = scale3(dProj, -1);
        }
      }

      const fallbackDepth = Math.max(150, norm3(sub3(sub3(p0Mm, scale3(dProj, Lmm * 0.8)), O2Mm)));
      const lastDepthMm = this.lastGoodLam2 && this.lastGoodLam2 > 1e-4 ? this.lastGoodLam2 * scaleMm : fallbackDepth;
      const steps = 31;

      const P1mid = add3(O2Mm, scale3(v2, lastDepthMm));
      if (P1mid[2] > 20) {
        if (hasDist1) {
          const p0 = projectPoint(cam1, P1mid);
          const p1 = projectPoint(cam1, add3(P1mid, scale3(dProj, 20)));
          if (p0 && p1) thetaCenter = Math.atan2(p1[0] - p0[0], p1[1] - p0[1]);
        } else {
          const am = dProj[0] * P1mid[2] - P1mid[0] * dProj[2];
          const bm = dProj[1] * P1mid[2] - P1mid[1] * dProj[2];
          thetaCenter = Math.atan2(am, bm);
        }
      }

      for (let k = 0; k < steps; k++) {
        const u = (2 * k) / (steps - 1) - 1;
        // Dense around lastDepthMm (~2.0 mm center step) while covering full ±120 mm carriage-return range
        const offsetMm = 120 * (0.24 * u + 0.76 * u * u * u);
        const lamMm = Math.max(80, lastDepthMm + offsetMm);
        const P1 = add3(O2Mm, scale3(v2, lamMm));
        if (P1[2] <= 20) continue;
        const pCap1 = projectPoint(cam1, P1);
        if (!pCap1) continue;
        let thetaRad;
        if (hasDist1) {
          const pMid1 = projectPoint(cam1, add3(P1, scale3(dProj, 20)));
          thetaRad = pMid1 ? Math.atan2(pMid1[0] - pCap1[0], pMid1[1] - pCap1[1]) : thetaCenter;
        } else {
          const a = dProj[0] * P1[2] - P1[0] * dProj[2];
          const b = dProj[1] * P1[2] - P1[1] * dProj[2];
          thetaRad = Math.atan2(a, b);
        }
        if (pCap1[0] >= 2 && pCap1[0] < cam1.w - 2 && pCap1[1] >= 2 && pCap1[1] < yMax) {
          probes.push({ x: pCap1[0], y: pCap1[1], thetaRad });
        }
      }

      if (hasDist1) {
        const pA = projectPoint(cam1, add3(O2Mm, scale3(v2, Math.max(80, lastDepthMm - 30))));
        const pB = projectPoint(cam1, add3(O2Mm, scale3(v2, Math.max(110, lastDepthMm + 30))));
        line = lineFromPoints(pA, pB);
      }
      if (!line) {
        const [x2u, y2u] = undistortPixel(cam2, x2c, y2c);
        const l1 = mul3x3TVec(F, [x2u, y2u, 1]);
        const ln = Math.hypot(l1[0], l1[1]);
        if (ln > 1e-12) line = [l1[0] / ln, l1[1] / ln, l1[2] / ln];
      }
    }

    if (!line) return null;
    const thetaHatRad = probes.length > 0 ? probes[probes.length >> 1].thetaRad : thetaCenter;
    return { line, probes, thetaHatRad, du2Px };
  }

  /**
   * 10-frame live epipolar check (used on startup to verify whether a saved calibration
   * is still valid before reusing it: requires median d_miss < 2.0 mm).
   */
  verifyLiveCalibration(stream1 = this.buf1, stream2 = this.buf2) {
    if (!this.calib || !this.geo) return { ok: false, medianMissMm: Infinity, pairs: 0 };
    const { R, t, du2Px, scaleMm } = this.calib;
    const { cam1, cam2, tRead1Ms, tRead2Ms } = this.geo;
    const dt0Ms = this.dt0Ms;
    const pairs = StereoCalibrator.buildSyncPairs(stream1, stream2, dt0Ms, 30, {
      cam1, cam2, tRead1Ms, tRead2Ms,
    });
    if (pairs.length < 8) return { ok: false, medianMissMm: Infinity, pairs: pairs.length };
    const misses = [];
    for (const p of pairs) {
      const tri = triangulateCapRays(cam1, cam2, R, t, p.x1, p.y1, p.x2, p.y2, du2Px, p.ux2, p.uy2);
      if (tri.valid) misses.push(tri.dMiss * scaleMm);
    }
    if (misses.length < 8) return { ok: false, medianMissMm: Infinity, pairs: misses.length };
    const med = medianSorted(misses);
    return { ok: med < 2.0, medianMissMm: med, pairs: misses.length };
  }
}

// ─── 1-Frame Static-Background Bump Detector & 3-DOF Rotation Recovery ──────

/**
 * Capture up to `maxPatches` high-gradient 2D static corner/texture patches strictly above `horizonY`,
 * preferring outer left/right margins and upper corners away from the writer's head/hand column.
 * Operates directly on a downsampled grayscale `Uint8Array` (e.g. 320x180) with zero DOM deps.
 */
export function captureBackgroundPatches(
  gray,
  w,
  h,
  { horizonY, marginFrac = 0.28, maxPatches = 24, patchR = 6, excludeRect = null } = {}
) {
  if (!gray || !(w > 2 * patchR + 4) || !(h > 2 * patchR + 4)) {
    return { w: w | 0, h: h | 0, patchR, horizonY: 0, patches: [] };
  }
  const horizonYPx =
    Number.isFinite(horizonY) && horizonY > 0
      ? (horizonY <= 1 ? Math.floor(horizonY * h) : Math.floor(horizonY))
      : Math.floor(h * 0.72);
  const pad = patchR + 2;
  const maxY = Math.min(h - 1 - pad, horizonYPx - patchR - 1);
  if (maxY < pad) {
    return { w, h, patchR, horizonY: horizonYPx, patches: [] };
  }
  const hasExcl =
    Boolean(excludeRect) &&
    Number.isFinite(excludeRect.x0) &&
    Number.isFinite(excludeRect.y0) &&
    Number.isFinite(excludeRect.x1) &&
    Number.isFinite(excludeRect.y1);

  const side = 2 * patchR + 1;
  const area = side * side;
  const leftBound = w * Math.max(0.05, Math.min(0.45, marginFrac));
  const rightBound = w - leftBound;
  const topStrip = Math.max(pad + 4, horizonYPx * 0.28);
  const step = Math.max(2, Math.floor(patchR / 2));
  const gStep = Math.max(1, Math.floor(patchR / 3));

  const cands = [];
  for (let y = pad; y <= maxY; y += step) {
    for (let x = pad; x <= w - 1 - pad; x += step) {
      if (
        hasExcl &&
        x + patchR >= excludeRect.x0 &&
        x - patchR <= excludeRect.x1 &&
        y + patchR >= excludeRect.y0 &&
        y - patchR <= excludeRect.y1
      ) {
        continue;
      }
      let sxx = 0, syy = 0, sxy = 0;
      for (let dy = -patchR; dy <= patchR; dy += gStep) {
        const rowOff = (y + dy) * w;
        const upOff = (y + dy - 1) * w;
        const dnOff = (y + dy + 1) * w;
        for (let dx = -patchR; dx <= patchR; dx += gStep) {
          const cx = x + dx;
          const gx = 0.5 * (gray[rowOff + cx + 1] - gray[rowOff + cx - 1]);
          const gy = 0.5 * (gray[dnOff + cx] - gray[upOff + cx]);
          sxx += gx * gx;
          syy += gy * gy;
          sxy += gx * gy;
        }
      }
      // Shi-Tomasi minimum eigenvalue guarantees 2D corner/texture strength (no 1D edge aperture drift!)
      const tr = sxx + syy;
      const disc = Math.sqrt(Math.max(0, (sxx - syy) * (sxx - syy) + 4 * sxy * sxy));
      const lamMin = 0.5 * (tr - disc);
      if (lamMin < 80) continue;

      const inOuterOrTop = x < leftBound || x > rightBound || y < topStrip;
      const score = lamMin * (inOuterOrTop ? 1.0 : 0.22);
      cands.push({ x, y, score, inOuterOrTop });
    }
  }

  cands.sort((a, b) => b.score - a.score);
  const minDist = Math.max(patchR * 2 + 2, Math.round(Math.min(w, h) * 0.08));
  const minDist2 = minDist * minDist;
  const chosen = [];
  const halfMax = Math.ceil(maxPatches / 2);
  let leftCount = 0;
  let rightCount = 0;

  const tryAccept = (c, enforceSideBalance) => {
    const isLeft = c.x < w * 0.5;
    if (enforceSideBalance) {
      if (isLeft && leftCount >= halfMax) return false;
      if (!isLeft && rightCount >= halfMax) return false;
    }
    for (let i = 0; i < chosen.length; i++) {
      const dx = c.x - chosen[i].x;
      const dy = c.y - chosen[i].y;
      if (dx * dx + dy * dy < minDist2) return false;
    }
    // Extract zero-mean unit-normalized Float32Array patch
    const patch = new Float32Array(area);
    let sum = 0;
    let k = 0;
    for (let dy = -patchR; dy <= patchR; dy++) {
      const ro = (c.y + dy) * w + (c.x - patchR);
      for (let dx = 0; dx < side; dx++) {
        const v = gray[ro + dx];
        patch[k++] = v;
        sum += v;
      }
    }
    const mean = sum / area;
    let sq = 0;
    for (let i = 0; i < area; i++) {
      const v = patch[i] - mean;
      patch[i] = v;
      sq += v * v;
    }
    const norm = Math.sqrt(sq);
    if (!(norm > side * 1.5)) return false;
    const invNorm = 1 / norm;
    for (let i = 0; i < area; i++) patch[i] *= invNorm;
    chosen.push({ x: c.x, y: c.y, patch, norm });
    if (isLeft) leftCount++;
    else rightCount++;
    return true;
  };

  // Pass 1: balanced left/right static outer-margin & top-strip patches for wide lever arm
  for (let i = 0; i < cands.length && chosen.length < maxPatches; i++) {
    if (cands[i].inOuterOrTop) tryAccept(cands[i], true);
  }
  // Pass 2: remaining outer/top patches without side cap
  for (let i = 0; i < cands.length && chosen.length < maxPatches; i++) {
    if (cands[i].inOuterOrTop) tryAccept(cands[i], false);
  }
  // Pass 3: fallback to inner region if frame margins lacked texture
  for (let i = 0; i < cands.length && chosen.length < maxPatches; i++) {
    if (!cands[i].inOuterOrTop) tryAccept(cands[i], false);
  }

  return { w, h, patchR, horizonY: horizonYPx, patches: chosen };
}

/**
 * Match saved static background patches against a current grayscale frame via 2-step coarse+fine
 * integral-image ZNCC search in `+-searchR`, parabolic + 4-step LK sub-pixel refinement, and
 * deterministic 2-ray closed-form SO(3) triad RANSAC + MAD consensus rejection against moving
 * foreground (head/shoulders/hand). Handles full perspective keystone bumps up to 12°.
 * Requires >= 8 inliers spanning > 35% of frame width.
 */
export function matchBackgroundPatches(
  refModel,
  gray,
  w,
  h,
  { searchR = 44, minZncc = 0.72, fullW = null, fullH = null, cam = null } = {}
) {
  const empty = { ok: false, inliers: 0, total: refModel?.patches?.length || 0, spanFrac: 0, medianShiftPx: 0, shiftX: 0, shiftY: 0, pairs: [] };
  if (!refModel || !Array.isArray(refModel.patches) || refModel.patches.length < 8 || !gray) return empty;
  if (w !== refModel.w || h !== refModel.h) return empty;

  const patchR = refModel.patchR;
  const side = 2 * patchR + 1;
  const area = side * side;
  const invArea = 1 / area;

  // Build exact integral images for O(1) patch mean & variance during ZNCC search
  const W1 = w + 1;
  const intSum = new Float64Array(W1 * (h + 1));
  const intSq = new Float64Array(W1 * (h + 1));
  for (let y = 0; y < h; y++) {
    let rowSum = 0;
    let rowSq = 0;
    const gRow = y * w;
    const prevRow = y * W1;
    const curRow = (y + 1) * W1;
    for (let x = 0; x < w; x++) {
      const v = gray[gRow + x];
      rowSum += v;
      rowSq += v * v;
      intSum[curRow + x + 1] = intSum[prevRow + x + 1] + rowSum;
      intSq[curRow + x + 1] = intSq[prevRow + x + 1] + rowSq;
    }
  }

  const evalZncc = (tpl, cx, cy) => {
    const x0 = cx - patchR;
    const y0 = cy - patchR;
    const x1 = x0 + side;
    const y1 = y0 + side;
    const r0 = y0 * W1;
    const r1 = y1 * W1;
    const sumI = intSum[r1 + x1] - intSum[r0 + x1] - intSum[r1 + x0] + intSum[r0 + x0];
    const sumI2 = intSq[r1 + x1] - intSq[r0 + x1] - intSq[r1 + x0] + intSq[r0 + x0];
    const varI = sumI2 - sumI * sumI * invArea;
    if (!(varI > 1e-2)) return -1;
    let dot = 0;
    let k = 0;
    for (let dy = 0; dy < side; dy++) {
      const go = (y0 + dy) * w + x0;
      for (let dx = 0; dx < side; dx++) {
        dot += tpl[k++] * gray[go + dx];
      }
    }
    return dot / Math.sqrt(varI);
  };

  const rawMatches = [];
  const lkSamp = new Float32Array(area);
  const lkGxs = new Float32Array(area);
  const lkGys = new Float32Array(area);
  const sampleBil = (px, py) => {
    const ix = Math.floor(px);
    const iy = Math.floor(py);
    const ax = px - ix;
    const ay = py - iy;
    const o0 = iy * w + ix;
    const o1 = o0 + w;
    return (
      (gray[o0] * (1 - ax) + gray[o0 + 1] * ax) * (1 - ay) +
      (gray[o1] * (1 - ax) + gray[o1 + 1] * ax) * ay
    );
  };
  const minRefX = patchR + 1.01;
  const maxRefX = w - patchR - 2.01;
  const minRefY = patchR + 1.01;
  const maxRefY = h - patchR - 2.01;

  for (let i = 0; i < refModel.patches.length; i++) {
    const p = refModel.patches[i];
    const minX = Math.max(patchR, p.x - searchR);
    const maxX = Math.min(w - 1 - patchR, p.x + searchR);
    const minY = Math.max(patchR, p.y - searchR);
    const maxY = Math.min(h - 1 - patchR, p.y + searchR);

    // 2-step coarse (step=2) + fine (±1 px) integral-image ZNCC search (~4x faster & reaches ±44 px / 12° bumps)
    let c1Score = -2, c1X = p.x, c1Y = p.y;
    let c2Score = -2, c2X = p.x, c2Y = p.y;
    for (let cy = minY; cy <= maxY; cy += 2) {
      for (let cx = minX; cx <= maxX; cx += 2) {
        const s = evalZncc(p.patch, cx, cy);
        if (s > c1Score) {
          if (Math.abs(cx - c1X) >= 4 || Math.abs(cy - c1Y) >= 4) {
            c2Score = c1Score; c2X = c1X; c2Y = c1Y;
          }
          c1Score = s; c1X = cx; c1Y = cy;
        } else if (s > c2Score && (Math.abs(cx - c1X) >= 4 || Math.abs(cy - c1Y) >= 4)) {
          c2Score = s; c2X = cx; c2Y = cy;
        }
      }
    }
    let bestScore = c1Score;
    let bestX = c1X;
    let bestY = c1Y;
    const refinePeak = (px0, py0) => {
      const fMinX = Math.max(minX, px0 - 1), fMaxX = Math.min(maxX, px0 + 1);
      const fMinY = Math.max(minY, py0 - 1), fMaxY = Math.min(maxY, py0 + 1);
      for (let cy = fMinY; cy <= fMaxY; cy++) {
        for (let cx = fMinX; cx <= fMaxX; cx++) {
          const s = evalZncc(p.patch, cx, cy);
          if (s > bestScore) {
            bestScore = s;
            bestX = cx;
            bestY = cy;
          }
        }
      }
    };
    refinePeak(c1X, c1Y);
    if (c2Score > c1Score - 0.12 && c2Score > minZncc - 0.25) refinePeak(c2X, c2Y);
    if (bestScore < minZncc) continue;

    // 3-point parabolic sub-pixel seed + 4-step gain/bias-invariant Gauss-Newton (Lucas-Kanade) refinement
    let subX = 0;
    let subY = 0;
    if (bestX > patchR && bestX < w - 1 - patchR) {
      const cL = evalZncc(p.patch, bestX - 1, bestY);
      const cR = evalZncc(p.patch, bestX + 1, bestY);
      const denomX = cL - 2 * bestScore + cR;
      if (denomX < -1e-6) subX = Math.max(-0.5, Math.min(0.5, (0.5 * (cL - cR)) / denomX));
    }
    if (bestY > patchR && bestY < h - 1 - patchR) {
      const cU = evalZncc(p.patch, bestX, bestY - 1);
      const cD = evalZncc(p.patch, bestX, bestY + 1);
      const denomY = cU - 2 * bestScore + cD;
      if (denomY < -1e-6) subY = Math.max(-0.5, Math.min(0.5, (0.5 * (cU - cD)) / denomY));
    }

    let fx = bestX + subX;
    let fy = bestY + subY;
    if (bestX >= minRefX && bestX <= maxRefX && bestY >= minRefY && bestY <= maxRefY) {
      let gxCur = bestX;
      let gyCur = bestY;
      let lkOk = true;
      for (let it = 0; it < 4; it++) {
        if (gxCur < minRefX || gxCur > maxRefX || gyCur < minRefY || gyCur > maxRefY) {
          lkOk = false;
          break;
        }
        let sumI = 0;
        let dotIT = 0;
        let k = 0;
        for (let dy = -patchR; dy <= patchR; dy++) {
          const py = gyCur + dy;
          for (let dx = -patchR; dx <= patchR; dx++) {
            const px = gxCur + dx;
            const v = sampleBil(px, py);
            const gx = 0.5 * (sampleBil(px + 1, py) - sampleBil(px - 1, py));
            const gy = 0.5 * (sampleBil(px, py + 1) - sampleBil(px, py - 1));
            lkSamp[k] = v;
            lkGxs[k] = gx;
            lkGys[k] = gy;
            sumI += v;
            dotIT += v * p.patch[k];
            k++;
          }
        }
        const beta = sumI * invArea;
        const alpha = dotIT; // T is zero-mean unit-norm
        let hxx = 0, hxy = 0, hyy = 0, bx = 0, by = 0;
        for (let j = 0; j < area; j++) {
          const e = alpha * p.patch[j] + beta - lkSamp[j];
          const gx = lkGxs[j];
          const gy = lkGys[j];
          hxx += gx * gx;
          hxy += gx * gy;
          hyy += gy * gy;
          bx += gx * e;
          by += gy * e;
        }
        const det = hxx * hyy - hxy * hxy;
        if (!(det > 1e-3)) {
          lkOk = false;
          break;
        }
        const stepX = (hyy * bx - hxy * by) / det;
        const stepY = (hxx * by - hxy * bx) / det;
        if (!Number.isFinite(stepX) || !Number.isFinite(stepY)) {
          lkOk = false;
          break;
        }
        gxCur = Math.max(bestX - 0.75, Math.min(bestX + 0.75, gxCur + stepX));
        gyCur = Math.max(bestY - 0.75, Math.min(bestY + 0.75, gyCur + stepY));
        if (Math.hypot(stepX, stepY) < 1e-4) break;
      }
      if (lkOk) {
        fx = gxCur;
        fy = gyCur;
      }
    }
    rawMatches.push({
      x0: p.x,
      y0: p.y,
      x1: fx,
      y1: fy,
      dx: fx - p.x,
      dy: fy - p.y,
      zncc: bestScore,
    });
  }

  if (rawMatches.length < 8) {
    return { ...empty, inliers: rawMatches.length };
  }

  // Deterministic 2-point RANSAC directly over exact closed-form SO(3) 2-ray triads:
  //   e1 = norm(rA + rB), e3 = norm(rA x rB), e2 = e3 x e1, dR = T1 * T0^T (det = +1, zero SVD in loop!).
  // Handles full perspective yaw/pitch/roll keystone up to 12° while rejecting moving head/shoulders!
  const camLow = makeIntrinsics(w, h, 0.74, cam);
  const r0s = rawMatches.map((m) => pixelToRay(camLow, m.x0, m.y0));
  const r1s = rawMatches.map((m) => pixelToRay(camLow, m.x1, m.y1));
  const ransacTol = Math.max(1.5, 0.008 * w);
  const angPairTol = (2.5 * ransacTol) / Math.max(1, camLow.f);
  const minTrace16Deg = 1 + 2 * Math.cos(16 * DEG);
  let bestInlIdx = [];
  let bestScore = -1;

  for (let i = 0; i < rawMatches.length; i++) {
    const r0i = r0s[i];
    const r1i = r1s[i];
    for (let j = i + 1; j < rawMatches.length; j++) {
      const r0j = r0s[j];
      const r1j = r1s[j];
      const c0 = cross3(r0i, r0j);
      const s0 = norm3(c0);
      if (s0 < 0.08) continue;
      const c1 = cross3(r1i, r1j);
      const s1 = norm3(c1);
      if (s1 < 0.06) continue;

      // Rigid rotation preserves inter-ray angle: reject inconsistent outlier pairs in O(1)
      const ang0 = Math.acos(Math.max(-1, Math.min(1, dot3(r0i, r0j))));
      const ang1 = Math.acos(Math.max(-1, Math.min(1, dot3(r1i, r1j))));
      if (Math.abs(ang0 - ang1) > angPairTol) continue;

      const e10 = normalize3(add3(r0i, r0j));
      const e30 = scale3(c0, 1 / s0);
      const e20 = cross3(e30, e10);

      const e11 = normalize3(add3(r1i, r1j));
      const e31 = scale3(c1, 1 / s1);
      const e21 = cross3(e31, e11);

      // dR = T1 * T0^T where T = [e1, e2, e3]
      const dR = [
        [
          e11[0] * e10[0] + e21[0] * e20[0] + e31[0] * e30[0],
          e11[0] * e10[1] + e21[0] * e20[1] + e31[0] * e30[1],
          e11[0] * e10[2] + e21[0] * e20[2] + e31[0] * e30[2],
        ],
        [
          e11[1] * e10[0] + e21[1] * e20[0] + e31[1] * e30[0],
          e11[1] * e10[1] + e21[1] * e20[1] + e31[1] * e30[1],
          e11[1] * e10[2] + e21[1] * e20[2] + e31[1] * e30[2],
        ],
        [
          e11[2] * e10[0] + e21[2] * e20[0] + e31[2] * e30[0],
          e11[2] * e10[1] + e21[2] * e20[1] + e31[2] * e30[1],
          e11[2] * e10[2] + e21[2] * e20[2] + e31[2] * e30[2],
        ],
      ];
      if (dR[0][0] + dR[1][1] + dR[2][2] < minTrace16Deg) continue;

      const inl = [];
      let score = 0;
      for (let k = 0; k < rawMatches.length; k++) {
        const proj = projectPoint(camLow, mul3x3Vec(dR, r0s[k]));
        if (!proj) continue;
        const mk = rawMatches[k];
        const err = Math.hypot(proj[0] - mk.x1, proj[1] - mk.y1);
        if (err <= ransacTol) {
          inl.push(k);
          score += 1 - (err * err) / (ransacTol * ransacTol);
        }
      }
      if (score > bestScore) {
        bestScore = score;
        bestInlIdx = inl;
      }
    }
  }

  // Exact Wahba/Procrustes SO(3) refit on RANSAC consensus + MAD outlier refinement
  let inlIdx = bestInlIdx;
  if (inlIdx.length >= 4) {
    const B = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const idx of inlIdx) {
      const r0 = r0s[idx], r1 = r1s[idx];
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) B[a][b] += r1[a] * r0[b];
    }
    const { U, V } = svd3x3(B);
    const Vt = transpose3(V);
    let dRRefit = mul3x3(U, Vt);
    if (det3(dRRefit) < 0) {
      dRRefit = mul3x3(U.map((row) => [row[0], row[1], -row[2]]), Vt);
    }
    const errs = rawMatches.map((m, k) => {
      const proj = projectPoint(camLow, mul3x3Vec(dRRefit, r0s[k]));
      return proj ? Math.hypot(proj[0] - m.x1, proj[1] - m.y1) : Infinity;
    });
    const inlErrs = inlIdx.map((idx) => errs[idx]).filter(Number.isFinite);
    const medErr = inlErrs.length ? medianSorted(inlErrs) : 1.0;
    const madTol = Math.max(1.2, Math.min(3.0, 3.0 * 1.4826 * Math.max(0.15, medErr)));
    const refined = [];
    for (let k = 0; k < rawMatches.length; k++) {
      if (errs[k] <= madTol) refined.push(k);
    }
    if (refined.length >= 4) inlIdx = refined;
  }

  let minX0 = Infinity;
  let maxX0 = -Infinity;
  for (const idx of inlIdx) {
    const x0 = rawMatches[idx].x0;
    if (x0 < minX0) minX0 = x0;
    if (x0 > maxX0) maxX0 = x0;
  }
  const spanFrac = inlIdx.length >= 2 ? (maxX0 - minX0) / w : 0;
  const sx = Number.isFinite(fullW) && fullW > 0 ? fullW / w : 1;
  const sy = Number.isFinite(fullH) && fullH > 0 ? fullH / h : 1;

  const pairs = inlIdx.map((idx) => {
    const m = rawMatches[idx];
    return {
      x0: m.x0 * sx,
      y0: m.y0 * sy,
      x1: m.x1 * sx,
      y1: m.y1 * sy,
      zncc: m.zncc,
    };
  });

  const dxs = pairs.map((p) => p.x1 - p.x0);
  const dys = pairs.map((p) => p.y1 - p.y0);
  const mags = pairs.map((p) => Math.hypot(p.x1 - p.x0, p.y1 - p.y0));
  const ok = pairs.length >= 8 && spanFrac > 0.35;

  return {
    ok,
    inliers: pairs.length,
    total: refModel.patches.length,
    spanFrac,
    medianShiftPx: mags.length ? medianSorted(mags) : 0,
    shiftX: dxs.length ? medianSorted(dxs) : 0,
    shiftY: dys.length ? medianSorted(dys) : 0,
    pairs,
  };
}

/**
 * Exact 3-DOF Wahba / Procrustes camera rotation recovery `dR` (det = +1) satisfying `r1 ≈ dR * r0`
 * from matched static background pairs `[{ x0, y0, x1, y1 }]` using `pixelToRay` and `svd3x3`.
 */
export function solveRotationFromMatches(cam, pairs) {
  if (!cam || !Array.isArray(pairs) || pairs.length < 3) return null;
  const B = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  const rays = [];
  for (let i = 0; i < pairs.length; i++) {
    const p = pairs[i];
    const r0 = pixelToRay(cam, p.x0, p.y0);
    const r1 = pixelToRay(cam, p.x1, p.y1);
    rays.push([r0, p]);
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) {
        B[a][b] += r1[a] * r0[b];
      }
    }
  }

  const { U, V } = svd3x3(B);
  const Vt = transpose3(V);
  let dR = mul3x3(U, Vt);
  if (det3(dR) < 0) {
    const Ufix = U.map((row) => [row[0], row[1], -row[2]]);
    dR = mul3x3(Ufix, Vt);
  }

  const trace = dR[0][0] + dR[1][1] + dR[2][2];
  const angleDeg = Math.acos(Math.max(-1, Math.min(1, 0.5 * (trace - 1)))) / DEG;

  let errSq = 0;
  let count = 0;
  for (let i = 0; i < rays.length; i++) {
    const [r0, p] = rays[i];
    const r1Pred = mul3x3Vec(dR, r0);
    const proj = projectPoint(cam, r1Pred);
    if (!proj) continue;
    const dx = proj[0] - p.x1;
    const dy = proj[1] - p.y1;
    errSq += dx * dx + dy * dy;
    count++;
  }
  const residualPx = count > 0 ? Math.sqrt(errSq / count) : Infinity;
  return { dR, angleDeg, residualPx };
}

/**
 * Apply a recovered 3-DOF camera bump rotation `dR` (where `p_cam_new = dR * p_cam_old` for static points)
 * to a calibration model, returning a fresh updated copy without mutating `calib`:
 *   - camIndex === 2 (Cam 2 bumped): R' = dR * R, t' = dR * t (paper plane in Cam 1 frame unchanged).
 *   - camIndex === 1 (Cam 1 / laptop lid bumped): R' = R * dR^T, t' = t,
 *     and paper plane (p0, ex, ey, np) in Cam 1 frame rotates by dR.
 */
export function applyCameraBumpRotation(calib, camIndex, dR) {
  if (!calib || !calib.R || !calib.t || !dR) {
    throw new Error('applyCameraBumpRotation requires a valid calibration and 3x3 rotation matrix dR.');
  }
  if (camIndex !== 1 && camIndex !== 2) {
    throw new Error(`Invalid camIndex ${camIndex}; expected 1 or 2.`);
  }
  const next = {
    ...calib,
    cam1: calib.cam1 ? normalizeCamIntrinsics(calib.cam1) : calib.cam1,
    cam2: calib.cam2 ? normalizeCamIntrinsics(calib.cam2) : calib.cam2,
  };
  if (camIndex === 2) {
    next.R = mul3x3(dR, calib.R);
    next.t = mul3x3Vec(dR, calib.t);
    if (calib.p0) next.p0 = [...calib.p0];
    if (calib.ex) next.ex = [...calib.ex];
    if (calib.ey) next.ey = [...calib.ey];
    if (calib.np) next.np = [...calib.np];
  } else {
    next.R = mul3x3(calib.R, transpose3(dR));
    next.t = [...calib.t];
    if (calib.p0) next.p0 = mul3x3Vec(dR, calib.p0);
    if (calib.ex) next.ex = mul3x3Vec(dR, calib.ex);
    if (calib.ey) next.ey = mul3x3Vec(dR, calib.ey);
    if (calib.np) next.np = mul3x3Vec(dR, calib.np);
  }
  next.bumpRecoveries = [
    ...(Array.isArray(calib.bumpRecoveries) ? calib.bumpRecoveries : []),
    { camIndex, dR: dR.map((row) => [...row]) },
  ];
  return next;
}

/**
 * 1D cross-camera clock-jump recovery (`[-90, +90] ms`, 2 ms coarse + 0.25 ms fine sweep).
 * Called when epipolar `d_miss` spikes while BOTH camera backgrounds remain static (< 0.5 px),
 * separating Continuity Camera / macOS transport latency jumps from genuine pen-cap slides.
 */
export function recoverClockDrift1D(calib, stream1, stream2, currentMissMm = null, currentDriftMs = 0) {
  if (!calib || !calib.R || !calib.t || !Array.isArray(stream1) || !Array.isArray(stream2)) {
    return { ok: false, reason: 'invalid-args', dt0DriftMs: currentDriftMs, medianMissMm: Infinity, pairs: 0 };
  }
  const cam1 = normalizeCamIntrinsics(calib.cam1);
  const cam2 = normalizeCamIntrinsics(calib.cam2);
  const { R, t, scaleMm } = calib;
  const du2Px = calib.du2Px ?? 0;
  const baseDt0 = calib.dt0Ms ?? 0;
  const tRead1Ms = clampTReadMs(calib.tRead1Ms ?? 0);
  const tRead2Ms = clampTReadMs(calib.tRead2Ms ?? 0);
  const rs1 = Math.abs(tRead1Ms) > 1e-6 ? { tReadMs: tRead1Ms, imgH: cam1.h } : null;
  const normConf = (c) => (!Number.isFinite(c) ? 1.0 : c > 1.0 ? c / 100.0 : c);

  // Collect moving Cam-2 observations so static pauses cannot produce degenerate zero-gradient fits
  const moving2 = [];
  let prevValid = null;
  for (let i = 0; i < stream2.length; i++) {
    const s = stream2[i];
    if (!s || !s.valid || !Number.isFinite(s.t) || !Number.isFinite(s.x) || !Number.isFinite(s.y)) continue;
    if (normConf(s.confidence) < 0.5) continue;
    let spd = Number.isFinite(s.vx) && Number.isFinite(s.vy) ? Math.hypot(s.vx, s.vy) : NaN;
    if (!Number.isFinite(spd) && prevValid) {
      const dtS = (s.t - prevValid.t) / 1000;
      if (dtS >= 0.004 && dtS <= 0.15) spd = Math.hypot(s.x - prevValid.x, s.y - prevValid.y) / dtS;
    }
    prevValid = s;
    if (Number.isFinite(spd) && spd >= 45.0) {
      const t2 = rowCapTimestamp(s.t, s.y, cam2.h, tRead2Ms);
      moving2.push({ s, t2 });
    }
  }
  if (moving2.length < 10) {
    return { ok: false, reason: 'insufficient-motion', dt0DriftMs: currentDriftMs, medianMissMm: Infinity, pairs: moving2.length };
  }

  const evalDrift = (driftMs) => {
    const dtTotal = baseDt0 + driftMs;
    const misses = [];
    for (let i = 0; i < moving2.length; i++) {
      const { s, t2 } = moving2[i];
      const s1 = resampleStreamAt(stream1, t2 - dtTotal, 150, rs1);
      if (!s1 || !s1.valid || normConf(s1.confidence) < 0.5) continue;
      const tri = triangulateCapRays(cam1, cam2, R, t, s1.x, s1.y, s.x, s.y, du2Px, s.ux, s.uy);
      if (!tri.valid) continue;
      const mm = tri.dMiss * scaleMm;
      if (Number.isFinite(mm)) misses.push(mm);
    }
    if (misses.length < 10) return { count: misses.length, medianMissMm: Infinity };
    return { count: misses.length, medianMissMm: medianSorted(misses) };
  };

  const baseEval = evalDrift(currentDriftMs);
  const refMiss = Number.isFinite(currentMissMm) && currentMissMm > 0
    ? Math.min(currentMissMm, Number.isFinite(baseEval.medianMissMm) ? baseEval.medianMissMm : currentMissMm)
    : baseEval.medianMissMm;

  let bestCoarseDrift = currentDriftMs;
  let bestCoarseMiss = Infinity;
  for (let d = -90; d <= 90; d += 2) {
    const r = evalDrift(d);
    if (r.medianMissMm < bestCoarseMiss) {
      bestCoarseMiss = r.medianMissMm;
      bestCoarseDrift = d;
    }
  }

  let bestDrift = bestCoarseDrift;
  let bestEval = { count: 0, medianMissMm: Infinity };
  const lo = Math.max(-90, bestCoarseDrift - 2.5);
  const hi = Math.min(90, bestCoarseDrift + 2.5);
  for (let d = lo; d <= hi + 1e-9; d += 0.25) {
    const r = evalDrift(d);
    if (r.medianMissMm < bestEval.medianMissMm) {
      bestEval = r;
      bestDrift = d;
    }
  }

  const ok =
    bestEval.count >= 10 &&
    bestEval.medianMissMm < 1.0 &&
    Number.isFinite(refMiss) &&
    bestEval.medianMissMm < 0.55 * refMiss;

  return {
    ok,
    dt0DriftMs: bestDrift,
    medianMissMm: bestEval.medianMissMm,
    baselineMissMm: refMiss,
    pairs: bestEval.count,
  };
}
