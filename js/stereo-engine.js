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
    if (best < 1e-12) return null;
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

// ─── Pinhole Camera Intrinsics & Rays ───────────────────────────────────────

export function makeIntrinsics(w = 1280, h = 720, fovRatio = 0.785) {
  return { w, h, cx: w * 0.5, cy: h * 0.5, f: w * fovRatio };
}

export function pixelToRay(cam, x, y) {
  return normalize3([(x - cam.cx) / cam.f, (y - cam.cy) / cam.f, 1]);
}

export function pixelToNorm(cam, x, y) {
  return [(x - cam.cx) / cam.f, (y - cam.cy) / cam.f];
}

export function projectPoint(cam, pCam) {
  if (pCam[2] <= 1e-6) return null;
  return [cam.cx + cam.f * (pCam[0] / pCam[2]), cam.cy + cam.f * (pCam[1] / pCam[2])];
}

// ─── Asynchronous Stream Resampling (4-Point Non-Uniform Catmull-Rom) ───────

/**
 * Resample a time-ordered stream `[{ t, x, y, ux, uy, valid, confidence }]` at `tTarget`
 * using 4-point non-uniform Hermite/Catmull-Rom cubic interpolation (handles jittery rVFC dt!).
 */
export function resampleStreamAt(buf, tTarget, maxGapMs = 120) {
  const n = buf.length;
  if (n < 2) return null;
  if (tTarget < buf[0].t || tTarget > buf[n - 1].t) return null;

  // Binary search for largest index i with buf[i].t <= tTarget
  let lo = 0, hi = n - 2;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (buf[mid].t <= tTarget) {
      if (buf[mid + 1].t >= tTarget) { lo = mid; break; }
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  const i = Math.max(0, Math.min(n - 2, lo));
  const p1 = buf[i], p2 = buf[i + 1];
  if (!p1.valid || !p2.valid) return null;
  const dt12 = p2.t - p1.t;
  if (dt12 <= 1e-6 || dt12 > maxGapMs) return null;

  const s = Math.max(0, Math.min(1, (tTarget - p1.t) / dt12));

  // Check if outer stencil points p0 and p3 are valid and contiguous for cubic interpolation
  const p0 = i > 0 ? buf[i - 1] : null;
  const p3 = i + 2 < n ? buf[i + 2] : null;
  const hasCubic =
    p0 && p0.valid && p1.t - p0.t > 1e-6 && p1.t - p0.t <= maxGapMs &&
    p3 && p3.valid && p3.t - p2.t > 1e-6 && p3.t - p2.t <= maxGapMs;

  const interpField = (key) => {
    const v1 = p1[key], v2 = p2[key];
    if (!hasCubic) return v1 + (v2 - v1) * s;
    const v0 = p0[key], v3 = p3[key];
    const m1 = ((v2 - v0) / (p2.t - p0.t)) * dt12;
    const m2 = ((v3 - v1) / (p3.t - p1.t)) * dt12;
    const s2 = s * s, s3 = s2 * s;
    const h00 = 2 * s3 - 3 * s2 + 1;
    const h10 = s3 - 2 * s2 + s;
    const h01 = -2 * s3 + 3 * s2;
    const h11 = s3 - s2;
    return h00 * v1 + h10 * m1 + h01 * v2 + h11 * m2;
  };

  const x = interpField('x');
  const y = interpField('y');
  let ux = interpField('ux');
  let uy = interpField('uy');
  const um = Math.hypot(ux, uy) || 1;
  ux /= um;
  uy /= um;

  const confidence = Math.min(p1.confidence ?? 100, p2.confidence ?? 100);
  return { t: tTarget, x, y, ux, uy, valid: true, confidence };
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
  constructor({ cam1 = makeIntrinsics(1280, 720, 0.785), cam2 = makeIntrinsics(1280, 720, 0.701), penLengthMm = 140 } = {}) {
    this.cam1 = { ...cam1 };
    this.cam2 = { ...cam2 };
    this.penLengthMm = penLengthMm;
    this.extrinsics = null; // { R, t, dt0Ms, du2Px, azimuthDeg, reprojPx, inlierRatio, volumeRatio }
    this.penScale = null;   // { Lu, scaleMm, pivotRmsMm, swingStdDeg }
    this.plane = null;      // { p0, ex, ey, np, sigmaZMm, zThreshMm }
  }

  /** Build synchronized frame pairs from stream1 and stream2 given candidate dt0Ms (`t1 = t2 - dt0Ms`). */
  static buildSyncPairs(stream1, stream2, dt0Ms, maxPairs = 260) {
    const valid2 = stream2.filter((s) => s.valid);
    if (valid2.length < 16 || stream1.length < 16) return [];
    const stride = Math.max(1, Math.floor(valid2.length / maxPairs));
    const pairs = [];
    for (let i = 0; i < valid2.length; i += stride) {
      const s2 = valid2[i];
      const s1 = resampleStreamAt(stream1, s2.t - dt0Ms, 120);
      if (!s1) continue;
      pairs.push({
        t: s2.t,
        x1: s1.x, y1: s1.y, ux1: s1.ux, uy1: s1.uy,
        x2: s2.x, y2: s2.y, ux2: s2.ux, uy2: s2.uy,
      });
    }
    return pairs;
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
   * Step 1 — 3D Pen Wave Calibration (~6s, strictly above both blindfold horizons).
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

    // 4. Joint 7-DOF Levenberg-Marquardt BA optimizing [wx, wy, wz, phi_t, psi_t, du2Px, dt0Ms]
    //    over symmetric 2D reprojection residuals of triangulated 3D cap points!
    const valid2 = stream2.filter((s) => s.valid);
    const t1Min = stream1[2].t + 15;
    const t1Max = stream1[stream1.length - 3].t - 15;
    const interior2 = valid2.filter((s) => s.t - dt0Ms >= t1Min && s.t - dt0Ms <= t1Max);
    const baStride = Math.max(1, Math.floor(interior2.length / 220));
    const baSamples2 = [];
    for (let i = 0; i < interior2.length; i += baStride) baSamples2.push(interior2[i]);

    let R = pose.R;
    let t = normalize3(pose.t);
    let du2Px = 0;
    let curDt = dt0Ms;

    const evalResiduals = (Rmat, tVec, du2, dt) => {
      const res = new Float64Array(baSamples2.length * 4 + 1);
      const huberDelta = 3.5;
      let validCount = 0;
      for (let i = 0; i < baSamples2.length; i++) {
        const s2 = baSamples2[i];
        const s1 = resampleStreamAt(stream1, s2.t - dt, 120);
        if (!s1) return null;
        const tri = triangulateCapRays(this.cam1, this.cam2, Rmat, tVec, s1.x, s1.y, s2.x, s2.y, du2, s2.ux, s2.uy);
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
        const x2c = s2.x + du2 * s2.ux;
        const y2c = s2.y + du2 * s2.uy;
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
      // Tiny weak zero-mean prior on du2Px prevents gauge drift when barrel tilt is nearly constant
      res[baSamples2.length * 4] = 0.015 * du2;
      return validCount >= Math.max(12, Math.floor(baSamples2.length * 0.85)) ? res : null;
    };

    const sumSq = (arr) => { let s = 0; for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i]; return s; };
    const eps = [1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 0.05, 0.05];
    let lambda = 1e-2;

    for (let it = 0; it < 20; it++) {
      const r0 = evalResiduals(R, t, du2Px, curDt);
      if (!r0) break;
      const cost0 = sumSq(r0);
      const [et1, et2] = tangentBasis(t);

      const applyDelta = (d) => {
        const Rn = mul3x3(rodrigues([d[0], d[1], d[2]]), R);
        const tn = normalize3(add3(t, add3(scale3(et1, d[3]), scale3(et2, d[4]))));
        const du = Math.max(-35, Math.min(35, du2Px + d[5]));
        const dt = Math.max(-dtRangeMs, Math.min(dtRangeMs, curDt + d[6]));
        return { Rn, tn, du, dt };
      };

      const M = r0.length;
      const J = Array.from({ length: 7 }, () => new Float64Array(M));
      for (let p = 0; p < 7; p++) {
        const dp = [0, 0, 0, 0, 0, 0, 0];
        dp[p] = eps[p];
        const { Rn, tn, du, dt } = applyDelta(dp);
        const rp = evalResiduals(Rn, tn, du, dt);
        if (!rp) continue;
        const invE = 1 / eps[p];
        for (let k = 0; k < M; k++) J[p][k] = (rp[k] - r0[k]) * invE;
      }

      const JtJ = Array.from({ length: 7 }, () => new Float64Array(7));
      const Jtr = new Float64Array(7);
      for (let a = 0; a < 7; a++) {
        for (let k = 0; k < M; k++) Jtr[a] += J[a][k] * r0[k];
        for (let b = a; b < 7; b++) {
          let s = 0;
          for (let k = 0; k < M; k++) s += J[a][k] * J[b][k];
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

        const { Rn, tn, du, dt } = applyDelta(delta);
        const r1 = evalResiduals(Rn, tn, du, dt);
        const cost1 = r1 ? sumSq(r1) : Infinity;
        if (cost1 < cost0) {
          R = Rn; t = tn; du2Px = du; curDt = dt;
          lambda = Math.max(1e-5, lambda * 0.35);
          accepted = true;
          const stepNorm = Math.hypot(...delta);
          if (stepNorm < 1e-4) it = 999;
          break;
        }
        lambda = Math.min(1e6, lambda * 5);
      }
      if (!accepted) break;
    }

    // 5. Final diagnostics: triangulated volume ratio, azimuth angle, RMS reprojection px
    const finalPairs = StereoCalibrator.buildSyncPairs(stream1, stream2, curDt, 300);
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
    if (pts3d.length < 12) throw new Error('Too few triangulated 3D wave points after bundle adjustment.');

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

    this.extrinsics = {
      R,
      t,
      dt0Ms: curDt,
      du2Px,
      azimuthDeg,
      reprojPx,
      inlierRatio: bestInliers.length / pairs.length,
      volumeRatio,
    };
    return this.extrinsics;
  }

  /**
   * Step 2 — Nib-Pinned Pivot (~2s, nib stationary on hidden paper while swirling pen top).
   * Closed-form least-squares pen length Lu in stereo baseline units -> metric mm scale!
   */
  solvePenLengthFromPivot(stream1, stream2, penLengthMm = this.penLengthMm) {
    if (!this.extrinsics) throw new Error('Complete Step 1 (3D Pen Wave) before pivot calibration.');
    const { R, t, dt0Ms, du2Px } = this.extrinsics;
    const pairs = StereoCalibrator.buildSyncPairs(stream1, stream2, dt0Ms, 400);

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

    const meanT = [0, 0, 0], meanD = [0, 0, 0];
    for (let i = 0; i < Ts.length; i++) {
      for (let k = 0; k < 3; k++) { meanT[k] += Ts[i][k]; meanD[k] += Ds[i][k]; }
    }
    for (let k = 0; k < 3; k++) { meanT[k] /= Ts.length; meanD[k] /= Ds.length; }

    // Measure angular swing std (reject if user barely tilted the pen!)
    const meanDHat = normalize3(meanD);
    let angSq = 0;
    for (const d of Ds) {
      const ang = Math.acos(Math.max(-1, Math.min(1, dot3(d, meanDHat)))) / DEG;
      angSq += ang * ang;
    }
    const swingStdDeg = Math.sqrt(angSq / Ds.length);
    if (swingStdDeg < 3.0) {
      throw new Error(`Swirl angle too small (${swingStdDeg.toFixed(1)}°) — pivot the pen top in a wider ~15–20° circle.`);
    }

    let num = 0, den = 0;
    for (let i = 0; i < Ts.length; i++) {
      const dT = sub3(Ts[i], meanT);
      const dD = sub3(Ds[i], meanD);
      num += dot3(dT, dD);
      den += dot3(dD, dD);
    }
    const Lu = -num / Math.max(1e-12, den);
    if (!(Lu > 1e-4)) {
      throw new Error('Could not solve positive pen length — keep the nib planted on one spot while swirling the top.');
    }

    const scaleMm = penLengthMm / Lu;
    const nibs = Ts.map((T, i) => add3(T, scale3(Ds[i], Lu)));
    const meanN = [0, 0, 0];
    for (const n of nibs) { meanN[0] += n[0]; meanN[1] += n[1]; meanN[2] += n[2]; }
    meanN[0] /= nibs.length; meanN[1] /= nibs.length; meanN[2] /= nibs.length;

    let resSq = 0;
    for (const n of nibs) {
      const d = dist3(n, meanN) * scaleMm;
      resSq += d * d;
    }
    const pivotRmsMm = Math.sqrt(resSq / nibs.length);
    if (pivotRmsMm > 6.5) {
      throw new Error(`Pivot nib residual too large (${pivotRmsMm.toFixed(1)} mm) — hold the nib firmly on one dot.`);
    }

    this.penLengthMm = penLengthMm;
    this.penScale = { Lu, scaleMm, pivotRmsMm, swingStdDeg };
    return this.penScale;
  }

  /** Helper: reconstruct 3D nib points for a calibration stroke on the hidden paper. */
  _reconstructNibPoints(stream1, stream2) {
    const { R, t, dt0Ms, du2Px } = this.extrinsics;
    const { Lu } = this.penScale;
    const pairs = StereoCalibrator.buildSyncPairs(stream1, stream2, dt0Ms, 400);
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

    const all = [...hNibs, ...vNibs];
    const p0 = [0, 0, 0];
    for (const p of all) { p0[0] += p[0]; p0[1] += p[1]; p0[2] += p[2]; }
    p0[0] /= all.length; p0[1] /= all.length; p0[2] /= all.length;

    const cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const p of all) {
      const d = sub3(p, p0);
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) cov[a][b] += d[a] * d[b];
    }
    const eig = jacobiEigenSymmetric(cov, 40);
    let np = normalize3([eig.vectors[2][0], eig.vectors[2][1], eig.vectors[2][2]]);
    // Orient normal strictly TOWARD cameras (Cam 1 is at origin, so O1 - p0 = -p0)
    if (dot3(np, scale3(p0, -1)) < 0) np = scale3(np, -1);

    // Horizontal stroke direction (average of first/last 20% for noise robustness)
    const meanSlice = (arr, a, b) => {
      const m = [0, 0, 0];
      const cnt = Math.max(1, b - a);
      for (let i = a; i < b; i++) { m[0] += arr[i][0]; m[1] += arr[i][1]; m[2] += arr[i][2]; }
      return [m[0] / cnt, m[1] / cnt, m[2] / cnt];
    };
    const hK = Math.max(2, Math.floor(hNibs.length * 0.2));
    const vK = Math.max(2, Math.floor(vNibs.length * 0.2));
    const hDir = sub3(meanSlice(hNibs, hNibs.length - hK, hNibs.length), meanSlice(hNibs, 0, hK));
    const vDir = sub3(meanSlice(vNibs, vNibs.length - vK, vNibs.length), meanSlice(vNibs, 0, vK));

    const ex = normalize3(sub3(hDir, scale3(np, dot3(hDir, np))));
    let ey = normalize3(cross3(np, ex));
    if (dot3(ey, vDir) < 0) ey = scale3(ey, -1);

    const { scaleMm } = this.penScale;
    let zSq = 0;
    for (const p of all) {
      const zMm = dot3(sub3(p, p0), np) * scaleMm;
      zSq += zMm * zMm;
    }
    const sigmaZMm = Math.sqrt(zSq / all.length);
    const zThreshMm = Math.max(0.85, Math.min(2.2, 2.4 * sigmaZMm));

    this.plane = { p0, ex, ey, np, sigmaZMm, zThreshMm };
    return this.plane;
  }

  getCalibrationModel() {
    if (!this.extrinsics || !this.penScale || !this.plane) return null;
    return {
      cam1: { ...this.cam1 },
      cam2: { ...this.cam2 },
      penLengthMm: this.penLengthMm,
      ...this.extrinsics,
      ...this.penScale,
      ...this.plane,
      calibratedAt: Date.now(),
    };
  }
}

// ─── StereoReconstructor (Live & Offline 3D Metric Nib Reconstruction) ──────

export class StereoReconstructor {
  constructor(calib = null) {
    this.calib = calib;
    this.buf1 = [];
    this.buf2 = [];
    this.maxBuf = 80;
    this.resetState();
  }

  setCalibration(calib) {
    this.calib = calib;
    this.resetState();
  }

  resetState() {
    this.buf1 = [];
    this.buf2 = [];
    this.lastGoodD = null;
    this.lastGoodLam1 = null;
    this.lastGoodLam2 = null;
    this.lastGoodT = null;
    this.vLam1 = 0;
    this.vLam2 = 0;
    this.lastPenDown = true;
    this.badMissStreak = 0;
    this.bumpWarning = false;
    this.lastMissMm = 0;
  }

  pushCam1(sample) {
    this.buf1.push(sample);
    if (this.buf1.length > this.maxBuf) this.buf1.shift();
  }

  pushCam2(sample) {
    this.buf2.push(sample);
    if (this.buf2.length > this.maxBuf) this.buf2.shift();
  }

  /**
   * Project 3D nib N (in stereo baseline units) into metric page coordinates (xMm, yMm, zMm).
   */
  _projectNibToPage(N) {
    const { p0, ex, ey, np, scaleMm } = this.calib;
    const rel = sub3(N, p0);
    return {
      xMm: dot3(rel, ex) * scaleMm,
      yMm: dot3(rel, ey) * scaleMm,
      zMm: dot3(rel, np) * scaleMm,
    };
  }

  /**
   * Plane-constrained 1-camera fallback when one camera drops out or d_miss spikes:
   * holds the smooth cap distance along the surviving camera's ray (`T_fb = O + lastLam * v`),
   * then solves the exact closed-form circle-plane intersection inside the surviving camera's
   * 3D barrel plane so the rigid pen of length Lu touches the calibrated paper plane (zMm = 0).
   */
  _reconstructSingleCamFallback(camIdx, s, tTarget, lamOverride = null) {
    if (!this.lastGoodD || !s || !s.valid) return null;
    const baseLam = camIdx === 1 ? this.lastGoodLam1 : this.lastGoodLam2;
    const vLam = camIdx === 1 ? this.vLam1 : this.vLam2;
    const dtSec = this.lastGoodT !== null ? Math.max(0, Math.min(0.25, (tTarget - this.lastGoodT) / 1000)) : 0;
    const lastLam = lamOverride !== null ? lamOverride : baseLam + vLam * dtSec * Math.exp(-dtSec / 0.12);
    if (!(lastLam > 1e-4)) return null;

    const { cam1, cam2, R, t, du2Px, Lu, p0, np } = this.calib;
    const stepPx = 40;
    let O, v, q;
    if (camIdx === 1) {
      O = [0, 0, 0];
      v = pixelToRay(cam1, s.x, s.y);
      q = pixelToRay(cam1, s.x + stepPx * s.ux, s.y + stepPx * s.uy);
    } else {
      O = scale3(mul3x3TVec(R, t), -1);
      const x2c = s.x + du2Px * s.ux;
      const y2c = s.y + du2Px * s.uy;
      v = mul3x3TVec(R, pixelToRay(cam2, x2c, y2c));
      q = mul3x3TVec(R, pixelToRay(cam2, x2c + stepPx * s.ux, y2c + stepPx * s.uy));
    }

    const nPlaneRaw = cross3(v, q);
    if (norm3(nPlaneRaw) < 1e-8) return null;
    const nPlane = normalize3(nPlaneRaw);

    // 3D cap on surviving camera's ray at smoothly-held cap range
    const Tfb = add3(O, scale3(v, lastLam));
    const hCap = dot3(sub3(Tfb, p0), np); // height of cap above paper plane (stereo units)

    // Orthonormal basis (ea, eb) of the surviving camera's 3D barrel plane
    const eaRaw = sub3(np, scale3(nPlane, dot3(np, nPlane)));
    const eaLen = norm3(eaRaw);
    if (eaLen < 1e-4) return null;
    const ea = scale3(eaRaw, 1 / eaLen);
    const eb = normalize3(cross3(nPlane, ea));

    // Exact rigid-rod paper contact: (Tfb + Lu*(alpha*ea + beta*eb) - p0) . np = 0
    const alpha = Math.max(-0.995, Math.min(0.995, -hCap / (Lu * eaLen)));
    const betaMag = Math.sqrt(Math.max(0, 1 - alpha * alpha));
    const dPlus = add3(scale3(ea, alpha), scale3(eb, betaMag));
    const dMinus = add3(scale3(ea, alpha), scale3(eb, -betaMag));
    const dFall = dot3(dPlus, this.lastGoodD) >= dot3(dMinus, this.lastGoodD) ? dPlus : dMinus;

    const N = add3(Tfb, scale3(dFall, Lu));
    const page = this._projectNibToPage(N);
    return {
      valid: true,
      xMm: page.xMm,
      yMm: page.yMm,
      zMm: 0,
      penDown: this.lastPenDown,
      zValid: false,
      fallback: true,
      missMm: this.lastMissMm,
      bumpWarning: this.bumpWarning,
      t: tTarget,
    };
  }

  /**
   * Reconstruct metric 3D nib pose at timestamp `tTarget` (in Cam 2's clock) using arbitrary
   * stream buffers (defaults to live ring buffers; pass full recorded streams for offline replay!).
   */
  reconstructAt(tTarget, stream1 = this.buf1, stream2 = this.buf2) {
    if (!this.calib) return null;
    const { cam1, cam2, R, t, dt0Ms, du2Px, Lu, scaleMm, zThreshMm } = this.calib;

    const s1 = resampleStreamAt(stream1, tTarget - dt0Ms, 120);
    const s2 = resampleStreamAt(stream2, tTarget, 120);

    if (s1 && s2) {
      const tri = triangulateCapRays(cam1, cam2, R, t, s1.x, s1.y, s2.x, s2.y, du2Px, s2.ux, s2.uy);
      const missMm = tri.valid ? tri.dMiss * scaleMm : Infinity;
      this.lastMissMm = Number.isFinite(missMm) ? missMm : this.lastMissMm;

      // Bump / Center Stage watchdog: both trackers confident yet epipolar miss > 4.0 mm for 15+ frames
      const bothHighConf = (s1.confidence ?? 100) >= 80 && (s2.confidence ?? 100) >= 80;
      if (bothHighConf && missMm > 4.0) {
        this.badMissStreak++;
        if (this.badMissStreak >= 15) this.bumpWarning = true;
      } else if (missMm <= 3.5) {
        this.badMissStreak = 0;
        this.bumpWarning = false;
      }

      if (tri.valid && missMm <= 3.5) {
        const bar = intersectBarrelPlanes(cam1, cam2, R, s1.x, s1.y, s1.ux, s1.uy, s2.x, s2.y, s2.ux, s2.uy, du2Px);
        if (bar) {
          if (this.lastGoodT !== null && this.lastGoodLam1 !== null) {
            const dt = (tTarget - this.lastGoodT) / 1000;
            if (dt > 0.004 && dt < 0.15) {
              const a = 0.35;
              this.vLam1 = this.vLam1 * (1 - a) + ((tri.lam1 - this.lastGoodLam1) / dt) * a;
              this.vLam2 = this.vLam2 * (1 - a) + ((tri.lam2 - this.lastGoodLam2) / dt) * a;
            }
          }
          this.lastGoodD = bar.d;
          this.lastGoodLam1 = tri.lam1;
          this.lastGoodLam2 = tri.lam2;
          this.lastGoodT = tTarget;
          const N = add3(tri.T, scale3(bar.d, Lu));
          const page = this._projectNibToPage(N);
          // Metric pen-up/down with 0.25 mm hysteresis
          const hyst = 0.25;
          const penDown = this.lastPenDown
            ? page.zMm < zThreshMm + hyst * 0.5
            : page.zMm < zThreshMm - hyst * 0.5;
          this.lastPenDown = penDown;
          return {
            valid: true,
            xMm: page.xMm,
            yMm: page.yMm,
            zMm: page.zMm,
            penDown,
            zValid: true,
            fallback: false,
            missMm,
            bumpWarning: this.bumpWarning,
            lam1: tri.lam1,
            lam2: tri.lam2,
            d: bar.d,
            t: tTarget,
          };
        }
      }

      // If stereo residual spiked (e.g. one tracker briefly glitched), fall back to higher-confidence camera
      const pick = (s2.confidence ?? 0) >= (s1.confidence ?? 0) ? 2 : 1;
      const fb = this._reconstructSingleCamFallback(pick, pick === 2 ? s2 : s1, tTarget);
      if (fb) return { ...fb, missMm: Number.isFinite(missMm) ? missMm : fb.missMm };
      return null;
    }

    if (s1) return this._reconstructSingleCamFallback(1, s1, tTarget);
    if (s2) return this._reconstructSingleCamFallback(2, s2, tTarget);
    return null;
  }

  /** Live tick helper: reconstructs at 1-frame (~34 ms) lookahead behind newest Cam 2 timestamp. */
  reconstructLatest() {
    if (!this.calib || this.buf2.length < 2) return null;
    const latestT2 = this.buf2[this.buf2.length - 1].t;
    const lookaheadMs = Math.max(0, 34 - Math.max(0, this.calib.dt0Ms));
    const tQuery = latestT2 - Math.min(40, lookaheadMs);
    return this.reconstructAt(tQuery, this.buf1, this.buf2);
  }

  /**
   * Post-recording zero-phase offline stereo reconstruction over complete raw dual streams.
   * Uses exact centered 4-point Catmull-Rom interpolation + light zero-phase Gaussian smoothing
   * (`smoothSigma = 0.65` frames @ 60fps ≈ 11 ms) to suppress white tracker angle jitter without
   * rounding 5 Hz letter strokes, then re-applies metric pen-up/down hysteresis.
   */
  reconstructSeries(stream1, stream2, { smoothSigma = 0.65 } = {}) {
    if (!this.calib || stream2.length < 4) return [];
    const saved = {
      d: this.lastGoodD,
      l1: this.lastGoodLam1,
      l2: this.lastGoodLam2,
      pd: this.lastPenDown,
      streak: this.badMissStreak,
      warn: this.bumpWarning,
      miss: this.lastMissMm,
    };
    this.lastGoodD = null;
    this.lastGoodLam1 = null;
    this.lastGoodLam2 = null;
    this.lastPenDown = true;
    this.badMissStreak = 0;
    this.bumpWarning = false;

    const raw = [];
    for (let i = 0; i < stream2.length; i++) {
      const out = this.reconstructAt(stream2[i].t, stream1, stream2);
      if (out && out.valid) raw.push({ ...out, _srcIdx: i });
    }

    // Two-sided range bridging across brief 1-camera occlusions (<= 25 frames):
    // linearly interpolate surviving camera's cap depth between exact stereo endpoints before & after gap!
    let k = 0;
    while (k < raw.length) {
      if (!raw[k].fallback) { k++; continue; }
      const gStart = k;
      while (k < raw.length && raw[k].fallback) k++;
      const gEnd = k; // exclusive
      const prev = gStart > 0 && !raw[gStart - 1].fallback ? raw[gStart - 1] : null;
      const next = gEnd < raw.length && !raw[gEnd].fallback ? raw[gEnd] : null;
      if (prev && next && gEnd - gStart <= 25) {
        const dtSpan = Math.max(1e-3, next.t - prev.t);
        const prev2 = gStart > 1 && !raw[gStart - 2].fallback ? raw[gStart - 2] : null;
        const next2 = gEnd + 1 < raw.length && !raw[gEnd + 1].fallback ? raw[gEnd + 1] : null;
        const hermite = (v0, v1, vp, vn, u) => {
          const m0 = vp !== null && prev2 ? ((v0 - vp) / Math.max(1e-3, prev.t - prev2.t)) * dtSpan : v1 - v0;
          const m1 = vn !== null && next2 ? ((vn - v1) / Math.max(1e-3, next2.t - next.t)) * dtSpan : v1 - v0;
          const u2 = u * u, u3 = u2 * u;
          return (2 * u3 - 3 * u2 + 1) * v0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * v1 + (u3 - u2) * m1;
        };
        for (let m = gStart; m < gEnd; m++) {
          const u = (raw[m].t - prev.t) / dtSpan;
          const s1 = resampleStreamAt(stream1, raw[m].t - this.calib.dt0Ms, 120);
          const s2 = resampleStreamAt(stream2, raw[m].t, 120);
          const camIdx = s1 ? 1 : s2 ? 2 : 0;
          if (!camIdx) continue;
          const lamInterp = camIdx === 1
            ? hermite(prev.lam1, next.lam1, prev2 ? prev2.lam1 : null, next2 ? next2.lam1 : null, u)
            : hermite(prev.lam2, next.lam2, prev2 ? prev2.lam2 : null, next2 ? next2.lam2 : null, u);
          this.lastGoodD = normalize3(add3(scale3(prev.d, 1 - u), scale3(next.d, u)));
          const bridged = this._reconstructSingleCamFallback(camIdx, camIdx === 1 ? s1 : s2, raw[m].t, lamInterp);
          if (bridged) raw[m] = { ...bridged, _srcIdx: raw[m]._srcIdx };
        }
      }
    }

    this.lastGoodD = saved.d;
    this.lastGoodLam1 = saved.l1;
    this.lastGoodLam2 = saved.l2;
    this.lastPenDown = saved.pd;
    this.badMissStreak = saved.streak;
    this.bumpWarning = saved.warn;
    this.lastMissMm = saved.miss;

    if (raw.length < 5 || smoothSigma < 0.25) return raw;

    const n = raw.length;
    const rad = Math.max(1, Math.min(4, Math.ceil(smoothSigma * 2.5)));
    const kern = [];
    for (let k = -rad; k <= rad; k++) kern.push(Math.exp(-(k * k) / (2 * smoothSigma * smoothSigma)));

    const smoothKey = (key, onlyZValid = false) => {
      const arr = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let sum = 0, wsum = 0;
        const ti = raw[i].t;
        for (let k = -rad; k <= rad; k++) {
          const j = i + k;
          if (j < 0 || j >= n) continue;
          if (Math.abs(raw[j].t - ti) > 85) continue;
          if (onlyZValid && !raw[j].zValid) continue;
          const w = kern[k + rad];
          sum += raw[j][key] * w;
          wsum += w;
        }
        arr[i] = wsum > 0 ? sum / wsum : raw[i][key];
      }
      return arr;
    };

    const sx = smoothKey('xMm');
    const sy = smoothKey('yMm');
    const sz = smoothKey('zMm', true);
    const { zThreshMm } = this.calib;
    let penDown = true;
    return raw.map((p, i) => {
      const zMm = p.zValid ? sz[i] : 0;
      if (p.zValid) {
        penDown = penDown ? zMm < zThreshMm + 0.12 : zMm < zThreshMm - 0.12;
      }
      return { ...p, xMm: sx[i], yMm: sy[i], zMm, penDown };
    });
  }

  /**
   * 10-frame live epipolar check (used on startup to verify whether a saved calibration
   * is still valid before reusing it: requires median d_miss < 2.0 mm).
   */
  verifyLiveCalibration(stream1 = this.buf1, stream2 = this.buf2) {
    if (!this.calib) return { ok: false, medianMissMm: Infinity, pairs: 0 };
    const { cam1, cam2, R, t, dt0Ms, du2Px, scaleMm } = this.calib;
    const pairs = StereoCalibrator.buildSyncPairs(stream1, stream2, dt0Ms, 30);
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
