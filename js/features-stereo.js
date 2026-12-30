/**
 * PenTop v4-Stereo (12-ch) & v5-Stereo (18-ch) metric nib + 3D barrel feature extractor.
 * Exact mirror of ml/features_stereo.py (verified by ml/test_stereo_parity.py).
 * All intermediate math runs in Float64 for bit-consistent Python <-> JS parity.
 */

export const F_STEREO = 12;
export const F_STEREO_V5 = 18;
export const STEP_RATIO_STEREO = 0.16;
export const MAX_STEPS_STEREO = 448;
export const MAX_STEPS_STEREO_V5 = 640;
const JUMP_CAP_H = 3.0;

function pct(values, q) {
  const v = Float64Array.from(values).sort();
  const i = (v.length - 1) * q;
  const lo = Math.floor(i);
  const hi = Math.min(v.length - 1, lo + 1);
  return v[lo] * (1 - (i - lo)) + v[hi] * (i - lo);
}

const clip = (v, a, b) => Math.max(a, Math.min(b, v));

function extractStereoCore(
  { x, y, z, zValid = null, t, dxPage = null, dyPage = null, dzPage = null, missMm = null },
  { zThreshMm = 1.0, stepRatio = STEP_RATIO_STEREO, maxSteps = MAX_STEPS_STEREO, inFeatures = F_STEREO } = {}
) {
  const N = x.length;
  if (N < 4) return null;

  const zv = zValid || new Float64Array(N).fill(1);

  // Robust line height H from pen-down samples (falls back to all samples if too few)
  const downYs = [];
  for (let i = 0; i < N; i++) {
    if (zv[i] > 0.5 && z[i] < zThreshMm) downYs.push(y[i]);
  }
  const yScale = downYs.length >= Math.max(10, Math.min(30, Math.floor(N * 0.06))) ? downYs : y;
  const yMed = pct(yScale, 0.5);
  let H = pct(yScale, 0.9) - pct(yScale, 0.1);
  if (!(H >= 1.0)) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < N; i++) {
      if (x[i] < lo) lo = x[i];
      if (x[i] > hi) hi = x[i];
    }
    const span = hi - lo;
    H = Number.isFinite(span) ? clip(span * 0.08, 2.5, 8.0) : 4.0;
  }

  const cum = new Float64Array(N);
  const v = new Float64Array(N);
  for (let i = 1; i < N; i++) {
    const segRaw = Math.hypot(x[i] - x[i - 1], y[i] - y[i - 1]);
    const dt = Math.max(1e-3, t[i] - t[i - 1]);
    v[i] = segRaw / dt;
    cum[i] = cum[i - 1] + Math.min(segRaw, JUMP_CAP_H * H);
  }
  v[0] = v[1];
  const tot = cum[N - 1];
  if (!(tot >= H * 0.15)) return null;

  const targetStep = Math.max(H * stepRatio, tot / maxSteps);
  const n = Math.max(16, Math.min(maxSteps, Math.floor(tot / targetStep + 0.5) + 1));

  const rx = new Float64Array(n);
  const ry = new Float64Array(n);
  const rz = new Float64Array(n);
  const rzv = new Float64Array(n);
  const rv = new Float64Array(n);
  const rt = new Float64Array(n);

  const FDim = inFeatures >= F_STEREO_V5 ? F_STEREO_V5 : F_STEREO;
  const hasD = FDim >= F_STEREO_V5 && dxPage && dyPage && dzPage;
  const rdx = hasD ? new Float64Array(n) : null;
  const rdy = hasD ? new Float64Array(n) : null;
  const rdz = hasD ? new Float64Array(n) : null;
  const rmiss = FDim >= F_STEREO_V5 ? new Float64Array(n) : null;

  let j = 0;
  for (let k = 0; k < n; k++) {
    const g = (k / (n - 1)) * tot;
    while (j < N - 2 && cum[j + 1] < g) j++;
    const d = cum[j + 1] - cum[j];
    const w = d > 0 ? clip((g - cum[j]) / d, 0, 1) : 0;
    rx[k] = x[j] + (x[j + 1] - x[j]) * w;
    ry[k] = y[j] + (y[j + 1] - y[j]) * w;
    rz[k] = z[j] + (z[j + 1] - z[j]) * w;
    rzv[k] = zv[j] + (zv[j + 1] - zv[j]) * w;
    rv[k] = v[j] + (v[j + 1] - v[j]) * w;
    rt[k] = t[j] + (t[j + 1] - t[j]) * w;
    if (hasD) {
      let ix = dxPage[j] + (dxPage[j + 1] - dxPage[j]) * w;
      let iy = dyPage[j] + (dyPage[j + 1] - dyPage[j]) * w;
      let iz = dzPage[j] + (dzPage[j + 1] - dzPage[j]) * w;
      const dn = Math.max(1e-6, Math.hypot(ix, iy, iz));
      rdx[k] = ix / dn;
      rdy[k] = iy / dn;
      rdz[k] = iz / dn;
    }
    if (rmiss) {
      rmiss[k] = missMm ? missMm[j] + (missMm[j + 1] - missMm[j]) * w : 0.5;
    }
  }

  const D = (a, k) => (k > 0 ? a[k] - a[k - 1] : a[1] - a[0]);
  const pos = [];
  for (let k = 0; k < n; k++) if (rv[k] > 1e-6) pos.push(rv[k]);
  const medV = pos.length > 0 ? pct(pos, 0.5) : 1.0;
  const meanDt = Math.max(1e-4, (rt[n - 1] - rt[0]) / (n - 1));

  let mdx = 0, mdy = 0, mdz = 0;
  if (hasD) {
    const vx = [], vy = [], vz = [];
    for (let k = 0; k < n; k++) {
      if (rzv[k] > 0.5) {
        vx.push(rdx[k]);
        vy.push(rdy[k]);
        vz.push(rdz[k]);
      }
    }
    const useValid = vx.length >= 8;
    mdx = pct(useValid ? vx : rdx, 0.5);
    mdy = pct(useValid ? vy : rdy, 0.5);
    mdz = pct(useValid ? vz : rdz, 0.5);
  }

  const data = new Float32Array(n * FDim);
  let pc = 1, ps = 0;
  for (let k = 0; k < n; k++) {
    const b = k * FDim;
    const dx = D(rx, k);
    const dy = D(ry, k);
    const dz = D(rz, k);
    const dtk = D(rt, k);
    const mag = Math.max(1e-6 * H, Math.hypot(dx, dy));
    const c = dx / mag;
    const s = dy / mag;

    data[b] = clip(dx / H, -2, 2);
    data[b + 1] = clip(dy / H, -2, 2);
    data[b + 2] = clip((ry[k] - yMed) / H, -2.5, 2.5);
    data[b + 3] = c;
    data[b + 4] = s;
    data[b + 5] = k ? clip(pc * c + ps * s, -1, 1) : 1;
    data[b + 6] = k ? clip(pc * s - ps * c, -1, 1) : 0;
    pc = c;
    ps = s;

    data[b + 7] = clip(Math.log1p(rv[k] / Math.max(1e-6, medV)), 0, 3) / 3;
    data[b + 8] = clip(Math.log1p(Math.max(0, dtk) / meanDt), 0, 3) / 3;

    if (rzv[k] > 0.5) {
      data[b + 9] = clip(rz[k] / H, -0.5, 2.5);
      data[b + 10] = clip(dz / H, -1.5, 1.5);
      const zArg = clip((rz[k] - zThreshMm) / 0.4, -20, 20);
      data[b + 11] = 1 / (1 + Math.exp(zArg));
    } else {
      data[b + 9] = 0;
      data[b + 10] = 0;
      data[b + 11] = 0.5;
    }

    if (FDim >= F_STEREO_V5) {
      if (hasD) {
        data[b + 12] = clip(4 * (rdx[k] - mdx), -2.5, 2.5);
        data[b + 13] = clip(4 * (rdy[k] - mdy), -2.5, 2.5);
        data[b + 14] = clip(4 * (rdz[k] - mdz), -2.5, 2.5);
        data[b + 15] = clip(10 * D(rdx, k), -2.5, 2.5);
        data[b + 16] = clip(10 * D(rdy, k), -2.5, 2.5);
      }
      data[b + 17] = rzv[k] > 0.5 ? Math.exp(-clip(rmiss[k], 0, 20) / 2.0) : 0;
    }
  }

  return { data, steps: n, inFeatures: FDim };
}

/** Extract (T, 12) Float32Array features for PenTop v4-Stereo. */
export function extractStereo12ch(
  { x, y, z, zValid = null, t },
  { zThreshMm = 1.0, stepRatio = STEP_RATIO_STEREO, maxSteps = MAX_STEPS_STEREO } = {}
) {
  return extractStereoCore({ x, y, z, zValid, t }, { zThreshMm, stepRatio, maxSteps, inFeatures: F_STEREO });
}

/** Extract (T, 18) Float32Array features for PenTop v5-Stereo. */
export function extractStereo18ch(
  { x, y, z, zValid = null, t, dxPage = null, dyPage = null, dzPage = null, missMm = null },
  { zThreshMm = 1.0, stepRatio = STEP_RATIO_STEREO, maxSteps = MAX_STEPS_STEREO_V5 } = {}
) {
  return extractStereoCore(
    { x, y, z, zValid, t, dxPage, dyPage, dzPage, missMm },
    { zThreshMm, stepRatio, maxSteps, inFeatures: F_STEREO_V5 }
  );
}

/**
 * Unpack packed stereo Float32Array into 12-ch (stride 5) or 18-ch (stride 9) stereo features.
 * Stride 5: [xMm, yMm, zMm, tRelMs, flags]
 * Stride 9: [xMm, yMm, zMm, tRelMs, flags, dxPage, dyPage, dzPage, missMm]
 */
export function extractStereoFromPacked(
  packed,
  { zThreshMm = 1.0, maxSteps = null, inFeatures = F_STEREO, stride = null } = {}
) {
  const FDim = inFeatures >= F_STEREO_V5 ? F_STEREO_V5 : F_STEREO;
  const effStride = stride || (FDim >= F_STEREO_V5 ? 9 : 5);
  const effMaxSteps = maxSteps || (FDim >= F_STEREO_V5 ? MAX_STEPS_STEREO_V5 : MAX_STEPS_STEREO);
  const rawN = Math.floor(packed.length / effStride);
  if (rawN < 4) return null;

  const validIdx = [];
  for (let i = 0; i < rawN; i++) {
    const b = i * effStride;
    const rawFlags = packed[b + 4];
    if (
      Number.isFinite(rawFlags) &&
      ((rawFlags | 0) & 2) === 0 &&
      Number.isFinite(packed[b]) &&
      Number.isFinite(packed[b + 1]) &&
      Number.isFinite(packed[b + 3])
    ) {
      validIdx.push(i);
    }
  }
  const N = validIdx.length;
  if (N < 4) return null;

  const x = new Float64Array(N);
  const y = new Float64Array(N);
  const z = new Float64Array(N);
  const zValid = new Float64Array(N);
  const t = new Float64Array(N);
  const hasExt = effStride >= 9;
  const dxPage = hasExt ? new Float64Array(N) : null;
  const dyPage = hasExt ? new Float64Array(N) : null;
  const dzPage = hasExt ? new Float64Array(N) : null;
  const missMm = hasExt ? new Float64Array(N) : null;
  let anyD = false;

  const t0 = packed[validIdx[0] * effStride + 3];
  for (let i = 0; i < N; i++) {
    const b = validIdx[i] * effStride;
    const flags = packed[b + 4] | 0;
    x[i] = packed[b];
    y[i] = packed[b + 1];
    const rawZ = packed[b + 2];
    const zOk = Number.isFinite(rawZ);
    z[i] = zOk ? rawZ : 0;
    t[i] = (packed[b + 3] - t0) / 1000;
    zValid[i] = zOk && (flags & 4) !== 0 ? 1 : 0;
    if (hasExt) {
      const dx = packed[b + 5], dy = packed[b + 6], dz = packed[b + 7], mm = packed[b + 8];
      if ((flags & 8) !== 0 && Number.isFinite(dx) && Number.isFinite(dy) && Number.isFinite(dz)) {
        dxPage[i] = dx;
        dyPage[i] = dy;
        dzPage[i] = dz;
        anyD = true;
      } else {
        dxPage[i] = 0;
        dyPage[i] = 0;
        dzPage[i] = -1;
      }
      missMm[i] = Number.isFinite(mm) ? mm : 0.5;
    }
  }

  const out = extractStereoCore(
    {
      x, y, z, zValid, t,
      dxPage: anyD ? dxPage : null,
      dyPage: anyD ? dyPage : null,
      dzPage: anyD ? dzPage : null,
      missMm: hasExt ? missMm : null,
    },
    { zThreshMm, maxSteps: effMaxSteps, inFeatures: FDim }
  );
  if (!out) return null;
  return {
    data: out.data,
    validSteps: out.steps,
    tensorSteps: out.steps,
    validOutT: Math.floor((out.steps + 1) / 2),
    inFeatures: out.inFeatures,
  };
}
