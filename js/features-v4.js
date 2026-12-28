/** PenTop v4 features for LIVE geometry. Exact mirror of ml/features_v4.py (see there for the channel list).
 *  Input points must be the raw pen-top path (lever 0). No pen-down flag is used. All maths in float64. */
export const F_V4 = 19;
const SIG_HP = 0.12, SIG_BASE = 0.15, SIG_H = 0.3, SIG_SM = 0.6;
export const GATE = -0.35;                 // rebuild the path when corr < GATE
export const LEVER_K = 1.75, CLOCK_STEP = 0.54, JUMP_CAP = 3;

function smooth(a, s) {
  const n = a.length;
  if (n < 5 || !(s >= 0.25) || !Number.isFinite(s)) return Float64Array.from(a);
  const r = Math.max(1, Math.min(25, Math.ceil(s * 2.5)));
  const k = new Float64Array(2 * r + 1);
  let sum = 0;
  for (let i = -r; i <= r; i++) sum += k[i + r] = Math.exp(-(i * i) / (2 * s * s));
  const o = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let v = 0;
    for (let j = -r; j <= r; j++) v += k[j + r] * a[Math.max(0, Math.min(n - 1, i + j))];
    o[i] = v / sum;
  }
  return o;
}

function pct(values, q) {
  const v = Float64Array.from(values).sort();
  const i = (v.length - 1) * q, lo = Math.floor(i), hi = Math.min(v.length - 1, lo + 1);
  return v[lo] * (1 - (i - lo)) + v[hi] * (i - lo);
}

const clip = (v, a, b) => Math.max(a, Math.min(b, v));

/** x, y, ux, uy, t (seconds): equal-length arrays with gaps already removed. ux = null when there is no shaft. */
export function extractV4({ x, y, ux, uy, t }, { yGain = 1.41, maxSteps = 448, gate = GATE, flat = false, clockStep = CLOCK_STEP, clock = 'combined' } = {}) {
  const N = x.length;
  if (N < 4) return null;
  const diffT = new Float64Array(N - 1);
  for (let i = 1; i < N; i++) diffT[i - 1] = t[i] - t[i - 1];
  const medDt = pct(diffT, 0.5);
  const dtm = Math.max(1e-3, medDt);
  if (!(dtm > 0) || !Number.isFinite(dtm)) return null;
  const has = Boolean(ux && uy);
  if (!has) { ux = new Float64Array(N); uy = new Float64Array(N).fill(1); }

  let corr = 0, scale = 0, slope = 0;
  if (has) {
    const s = SIG_HP / dtm;
    const hp = (a) => { const b = smooth(a, s); return smooth(Float64Array.from(a, (v, i) => v - b[i]), SIG_SM); };
    const tx = hp(x), ty = hp(y), qx = hp(ux), qy = hp(uy);
    let c = 0, tt = 0, qq = 0, ct = 0, cq = 0;
    for (let i = 0; i < N; i++) {
      const q = qy[i] * yGain, a = flat ? 0 : 1;      // flat page (invertY on): only x swings opposite the nib
      tt += tx[i] * tx[i] + ty[i] * ty[i]; qq += qx[i] * qx[i] + q * q;
      c += tx[i] * qx[i] + a * ty[i] * q; ct += tx[i] * tx[i] + a * ty[i] * ty[i]; cq += qx[i] * qx[i] + a * q * q;
    }
    if (tt > 0 && qq > 1e-12) scale = Math.sqrt(tt / qq);
    if (ct > 0 && cq > 1e-12) { corr = c / Math.sqrt(ct * cq); slope = c / cq; }
  }
  const mx = pct(ux, 0.5), my = pct(uy, 0.5);
  const wx = Float64Array.from(ux, (v) => v - mx), wy = Float64Array.from(uy, (v) => (v - my) * yGain);
  const px = Float64Array.from(x), py = Float64Array.from(y);
  if (scale > 0 && corr < gate) {
    const k = LEVER_K * Math.abs(slope), m = Math.max(1e-9, Math.hypot(mx, my)), ax = mx / m, ay = my / m;
    const bx = smooth(x, SIG_BASE / dtm), by = smooth(y, SIG_BASE / dtm);
    for (let i = 0; i < N; i++) {
      const al = flat ? 0 : (x[i] - bx[i]) * ax + ((y[i] - by[i]) / yGain) * ay;
      px[i] = x[i] + k * wx[i] - 2 * al * ax; py[i] = y[i] + k * wy[i] - 2 * al * ay * yGain;
    }
  }
  const yMed = pct(py, 0.5);
  const slow = smooth(py, SIG_H / dtm);       // H = size of fast vertical motion: ignores drift, slope and slow lifts
  let fm = 0, fv = 0;
  for (let i = 0; i < N; i++) fm += (py[i] - slow[i]) / N;
  for (let i = 0; i < N; i++) fv += (py[i] - slow[i] - fm) ** 2 / N;
  let H = 2.56 * Math.sqrt(fv);
  if (!(H >= 1e-5)) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < N; i++) { lo = Math.min(lo, x[i]); hi = Math.max(hi, x[i]); }
    const span = hi - lo;
    H = Number.isFinite(span) ? Math.max(1e-4, span * 0.15) : 1e-4;
  }
  const rms = (a, b) => {
    const p = smooth(a, SIG_HP / dtm), q = smooth(b, SIG_HP / dtm);
    let r = 0;
    for (let i = 0; i < N; i++) r += ((a[i] - p[i]) ** 2 + (b[i] - q[i]) ** 2) / N;
    return Math.sqrt(r);
  };
  const sT = rms(x, y), sq = rms(wx, wy);
  if (!(sT >= 1e-9)) return null;
  const cum = new Float64Array(N), v = new Float64Array(N);
  for (let i = 1; i < N; i++) {
    v[i] = Math.hypot(px[i] - px[i - 1], py[i] - py[i - 1]) / Math.max(1e-3, t[i] - t[i - 1]);
    let c = Math.min(Math.hypot(x[i] - x[i - 1], y[i] - y[i - 1]) / sT, JUMP_CAP);
    if (has && sq > 1e-6) c = Math.hypot(c, Math.hypot(wx[i] - wx[i - 1], wy[i] - wy[i - 1]) / sq);
    cum[i] = cum[i - 1] + c;
  }
  v[0] = v[1];
  let tot = cum[N - 1];
  const n = Math.max(16, Math.min(maxSteps, Math.floor(tot / clockStep + 0.5) + 1));
  if (clock === 'time') {
    for (let i = 1; i < N; i++) cum[i] = cum[i - 1] + Math.min(Math.max(1e-3, t[i] - t[i - 1]), 0.1);
    tot = cum[N - 1];
  }

  const mk = () => new Float64Array(n);
  const rx = mk(), ry = mk(), rtx = mk(), rty = mk(), rv = mk(), rux = mk(), ruy = mk(), rt = mk();
  let j = 0;
  for (let k = 0; k < n; k++) {
    const g = (k / (n - 1)) * tot;
    while (j < N - 2 && cum[j + 1] < g) j++;
    const d = cum[j + 1] - cum[j], w = d > 0 ? clip((g - cum[j]) / d, 0, 1) : 0;
    const I = (a) => a[j] + (a[j + 1] - a[j]) * w;
    rx[k] = I(px); ry[k] = I(py); rtx[k] = I(x); rty[k] = I(y); rv[k] = I(v); rux[k] = I(ux); ruy[k] = I(uy); rt[k] = I(t);
  }
  const D = (a, k) => (k > 0 ? a[k] - a[k - 1] : a[1] - a[0]);
  const pos = rv.filter((q) => q > 1e-9), med = pos.length ? pct(pos, 0.5) : 1;
  const uxMed = pct(rux, 0.5), uyMed = pct(ruy, 0.5), meanDt = Math.max(1e-4, (rt[n - 1] - rt[0]) / (n - 1));
  const logScale = has && scale > 0 ? clip(Math.log2(Math.max(1e-6, scale / H)) / 4, -1, 1.5) : 0;
  const data = new Float32Array(n * F_V4);
  let pc = 1, ps = 0;
  for (let k = 0; k < n; k++) {
    const b = k * F_V4, dx = D(rx, k), dy = D(ry, k), mag = Math.max(1e-6 * H, Math.hypot(dx, dy)), c = dx / mag, s = dy / mag;
    data[b] = clip(dx / H, -2, 2); data[b + 1] = clip(dy / H, -2, 2); data[b + 2] = clip((ry[k] - yMed) / H, -2.5, 2.5);
    data[b + 3] = c; data[b + 4] = s;
    data[b + 5] = k ? clip(pc * c + ps * s, -1, 1) : 1; data[b + 6] = k ? clip(pc * s - ps * c, -1, 1) : 0;
    pc = c; ps = s;
    data[b + 18] = flat ? 1 : 0;
    data[b + 7] = clip(Math.log1p(rv[k] / med), 0, 3) / 3;
    data[b + 11] = clip(Math.log1p(Math.max(0, D(rt, k)) / meanDt), 0, 3) / 3;
    data[b + 12] = clip(D(rtx, k) / H, -2, 2); data[b + 13] = clip(D(rty, k) / H, -2, 2);
    if (has) {
      data[b + 8] = clip((rux[k] - uxMed) * 4, -2, 2); data[b + 9] = clip((ruy[k] - uyMed) * 4, -2, 2);
      const i = Math.max(1, k);
      let d = Math.atan2(rux[i], ruy[i]) - Math.atan2(rux[i - 1], ruy[i - 1]);
      if (d > Math.PI) d -= 2 * Math.PI; if (d < -Math.PI) d += 2 * Math.PI;
      data[b + 10] = clip(d * 5, -2, 2);
      data[b + 14] = clip((D(rux, k) * scale) / H, -2, 2); data[b + 15] = clip((D(ruy, k) * yGain * scale) / H, -2, 2);
      data[b + 16] = corr; data[b + 17] = logScale;
    }
  }
  return { data, steps: n, inFeatures: F_V4 };
}

/** Same call shape as the v3 extractors: points [{x, y, ux, uy, t (ms), gap}] at lever 0. */
export function extractV4FromPoints(pts, opts) {
  const p = pts.filter((q) => !q.gap && Number.isFinite(q.x) && Number.isFinite(q.y) && Number.isFinite(q.t));
  if (p.length < 4) return null;
  const N = p.length;
  const x = new Float64Array(N);
  const y = new Float64Array(N);
  const ux = new Float64Array(N);
  const uy = new Float64Array(N);
  const t = new Float64Array(N);
  const t0 = p[0].t;
  let hasShaft = false;
  for (let i = 0; i < N; i++) {
    const q = p[i];
    x[i] = q.x;
    y[i] = q.y;
    t[i] = (q.t - t0) / 1000;
    const validU = Number.isFinite(q.ux) && Number.isFinite(q.uy);
    if (validU && (Math.abs(q.ux) > 1e-6 || Math.abs(q.uy - 1) > 1e-6)) hasShaft = true;
    ux[i] = validU ? q.ux : 0;
    uy[i] = validU ? q.uy : 1;
  }
  return extractV4({ x, y, ux: hasShaft ? ux : null, uy: hasShaft ? uy : null, t }, opts);
}
