/**
 * PenTop v4-Stereo 12-channel metric nib + height feature extractor.
 * Exact mirror of ml/features_stereo.py (verified by ml/test_stereo_parity.py).
 * All intermediate math runs in Float64 for bit-consistent Python <-> JS parity.
 */

export const F_STEREO = 12;
export const STEP_RATIO_STEREO = 0.16;
export const MAX_STEPS_STEREO = 448;
const JUMP_CAP_H = 3.0;

function pct(values, q) {
  const v = Float64Array.from(values).sort();
  const i = (v.length - 1) * q;
  const lo = Math.floor(i);
  const hi = Math.min(v.length - 1, lo + 1);
  return v[lo] * (1 - (i - lo)) + v[hi] * (i - lo);
}

const clip = (v, a, b) => Math.max(a, Math.min(b, v));

/**
 * Extract (T, 12) Float32Array features from metric stereo nib arrays (xMm, yMm, zMm, zValid, tSec).
 */
export function extractStereo12ch(
  { x, y, z, zValid = null, t },
  { zThreshMm = 1.0, stepRatio = STEP_RATIO_STEREO, maxSteps = MAX_STEPS_STEREO } = {}
) {
  const N = x.length;
  if (N < 4) return null;

  const zv = zValid || new Float64Array(N).fill(1);

  // Robust line height H from pen-down samples (falls back to all samples if too few)
  const downYs = [];
  for (let i = 0; i < N; i++) {
    if (zv[i] > 0.5 && z[i] < zThreshMm) downYs.push(y[i]);
  }
  const yScale = downYs.length >= Math.max(8, Math.floor(N * 0.2)) ? downYs : y;
  const yMed = pct(yScale, 0.5);
  let H = pct(yScale, 0.9) - pct(yScale, 0.1);
  if (H < 1.0) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < N; i++) {
      if (x[i] < lo) lo = x[i];
      if (x[i] > hi) hi = x[i];
    }
    H = Math.max(2.0, (hi - lo) * 0.15);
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
  if (tot < H * 0.15) return null;

  const targetStep = Math.max(H * stepRatio, tot / maxSteps);
  const n = Math.max(16, Math.min(maxSteps, Math.floor(tot / targetStep + 0.5) + 1));

  const rx = new Float64Array(n);
  const ry = new Float64Array(n);
  const rz = new Float64Array(n);
  const rzv = new Float64Array(n);
  const rv = new Float64Array(n);
  const rt = new Float64Array(n);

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
  }

  const D = (a, k) => (k > 0 ? a[k] - a[k - 1] : a[1] - a[0]);
  const pos = [];
  for (let k = 0; k < n; k++) if (rv[k] > 1e-6) pos.push(rv[k]);
  const medV = pos.length > 0 ? pct(pos, 0.5) : 1.0;
  const meanDt = Math.max(1e-4, (rt[n - 1] - rt[0]) / (n - 1));

  const data = new Float32Array(n * F_STEREO);
  let pc = 1, ps = 0;
  for (let k = 0; k < n; k++) {
    const b = k * F_STEREO;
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
  }

  return { data, steps: n, inFeatures: F_STEREO };
}

/** Unpack stride-5 Float32Array [xMm, yMm, zMm, tRelMs, flags] into 12-ch stereo features. */
export function extractStereoFromPacked(packed, { zThreshMm = 1.0, maxSteps = MAX_STEPS_STEREO } = {}) {
  const rawN = Math.floor(packed.length / 5);
  if (rawN < 4) return null;
  const validIdx = [];
  for (let i = 0; i < rawN; i++) {
    const b = i * 5;
    const flags = packed[b + 4];
    if ((flags & 2) === 0 && Number.isFinite(packed[b]) && Number.isFinite(packed[b + 1])) {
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
  const t0 = packed[validIdx[0] * 5 + 3] || 0;

  for (let i = 0; i < N; i++) {
    const b = validIdx[i] * 5;
    const flags = packed[b + 4];
    x[i] = packed[b];
    y[i] = packed[b + 1];
    z[i] = packed[b + 2];
    t[i] = ((packed[b + 3] || 0) - t0) / 1000;
    zValid[i] = (flags & 4) !== 0 ? 1 : 0;
  }
  const out = extractStereo12ch({ x, y, z, zValid, t }, { zThreshMm, maxSteps });
  if (!out) return null;
  return {
    data: out.data,
    validSteps: out.steps,
    tensorSteps: out.steps,
    validOutT: Math.floor((out.steps + 1) / 2),
    inFeatures: F_STEREO,
  };
}
