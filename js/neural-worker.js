/**
 * PenTop Dedicated Inference Web Worker (ES Module — Optimized v3)
 *
 * Runs ALL heavy neural work completely OFF the UI main thread (0 ms UI jank):
 *  - ONNX Runtime Web WASM SIMD (auto 2-4 threads when COOP/COEP isolated!)
 *  - Strict Pad-to-288 alignment (matches batched training SE/BN stats!)
 *  - Strict `tensor.dispose()` on every input & output tensor (zero VRAM/WASM leaks)
 *  - Lazy loading of the word list and character n-gram
 *  - CTC prefix beam search with one language model for every character (mirrors ml/beam_search.py exactly;
 *    ml/test_decoder_parity.py checks it). Settings come from models/charlm.json
 *  - Uncalibrated clips: every lever length is read, and the readings are combined into one text per line
 *  - Two-camera lines: the one-camera model reads camera 1 as well, and the text that fits both readings best wins.
 *    Anything missing (its file, camera 1 frames, memory) only costs that second reading, never the line
 */

import { extractV4 } from './features-v4.js';
import { extractStereoFromPacked } from './features-stereo.js';

const ORT_MODULE_URL = '/vendor/ort/ort.wasm.min.mjs';
const META_URLS = {
  mono: '/models/pentop-ctc-meta.json',
  stereo: '/models/pentop-v4-stereo-meta.json',
};
const LEXICON_URL = '/models/lexicon-50k.json';
const CHAR_LM_URL = '/models/charlm.json';

let ort = null;
let session = null;
let meta = null;
let activeMode = null;
let partnerLoading = null; // promise of { session, meta }: the one-camera model, kept beside the two-camera one while both read a line
let vocab = null;
let languageModel = null;
let lexLoadingPromise = null;

function percentileSorted(sorted, q) {
  if (sorted.length === 0) return 0;
  const idx = (sorted.length - 1) * q;
  const lo = Math.floor(idx);
  const hi = Math.min(sorted.length - 1, lo + 1);
  const w = idx - lo;
  return sorted[lo] * (1 - w) + sorted[hi] * w;
}

function logSumExp2(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  if (a > b) return a + Math.log1p(Math.exp(b - a));
  return b + Math.log1p(Math.exp(a - b));
}

/**
 * Unpack zero-copy Float32Array [x, y, ux, uy, t, flags] (stride 6) and extract
 * 8-ch or 11-ch features padded to `padSteps` (matching training SE/BN distribution).
 */
function extractFromPacked(packed, stepRatio = 0.19, maxSteps = 288, inFeatures = 11, padSteps = 288) {
  const rawN = Math.floor(packed.length / 6);
  if (rawN < 4) return null;

  // Filter non-gap finite points
  const validIdx = [];
  for (let i = 0; i < rawN; i++) {
    const b = i * 6;
    const flags = packed[b + 5];
    const isGap = (flags & 2) !== 0;
    if (!isGap && Number.isFinite(packed[b]) && Number.isFinite(packed[b + 1])) {
      validIdx.push(i);
    }
  }
  const N = validIdx.length;
  if (N < 4) return null;

  const xs = new Float32Array(N);
  const ys = new Float32Array(N);
  const ts = new Float32Array(N);
  const uxs = new Float32Array(N);
  const uys = new Float32Array(N);
  const downYs = [];
  let hasShaft = false;

  const t0 = packed[validIdx[0] * 6 + 4] || 0;
  for (let i = 0; i < N; i++) {
    const b = validIdx[i] * 6;
    xs[i] = packed[b];
    ys[i] = packed[b + 1];
    const ux = packed[b + 2];
    const uy = packed[b + 3];
    ts[i] = ((packed[b + 4] || 0) - t0) / 1000;
    const flags = packed[b + 5];
    if ((flags & 1) !== 0) downYs.push(ys[i]);
    if (Number.isFinite(ux) && Number.isFinite(uy) && (Math.abs(ux) > 1e-6 || Math.abs(uy) > 1e-6)) {
      uxs[i] = ux;
      uys[i] = uy;
      hasShaft = true;
    } else {
      uxs[i] = 0;
      uys[i] = 1;
    }
  }

  const scaleYs = downYs.length >= Math.max(8, N * 0.25) ? downYs : Array.from(ys);
  scaleYs.sort((a, b) => a - b);
  const yMed = percentileSorted(scaleYs, 0.5);
  let H = percentileSorted(scaleYs, 0.9) - percentileSorted(scaleYs, 0.1);
  if (H < 1e-5) {
    let minX = Infinity, maxX = -Infinity;
    for (let i = 0; i < N; i++) {
      if (xs[i] < minX) minX = xs[i];
      if (xs[i] > maxX) maxX = xs[i];
    }
    H = Math.max(1e-4, (maxX - minX) * 0.15);
  }

  const cumS = new Float32Array(N);
  const vSpeed = new Float32Array(N);
  cumS[0] = 0;
  for (let i = 1; i < N; i++) {
    const segLen = Math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
    const dt = Math.max(1e-3, ts[i] - ts[i - 1]);
    cumS[i] = cumS[i - 1] + segLen;
    vSpeed[i] = segLen / dt;
  }
  vSpeed[0] = vSpeed[1];

  const totalS = cumS[N - 1];
  if (totalS < H * 0.1) return null;

  const targetStep = Math.max(H * stepRatio, totalS / maxSteps);
  const nSteps = Math.max(16, Math.min(maxSteps, Math.round(totalS / targetStep) + 1));

  const rx = new Float32Array(nSteps);
  const ry = new Float32Array(nSteps);
  const rspeed = new Float32Array(nSteps);
  const rux = new Float32Array(nSteps);
  const ruy = new Float32Array(nSteps);

  let segIdx = 0;
  for (let k = 0; k < nSteps; k++) {
    const s = nSteps > 1 ? (k / (nSteps - 1)) * totalS : 0;
    while (segIdx < N - 2 && cumS[segIdx + 1] < s) segIdx++;
    const s0 = cumS[segIdx];
    const s1 = cumS[segIdx + 1];
    const w = s1 > s0 ? Math.max(0, Math.min(1, (s - s0) / (s1 - s0))) : 0;
    rx[k] = xs[segIdx] + (xs[segIdx + 1] - xs[segIdx]) * w;
    ry[k] = ys[segIdx] + (ys[segIdx + 1] - ys[segIdx]) * w;
    rspeed[k] = vSpeed[segIdx] + (vSpeed[segIdx + 1] - vSpeed[segIdx]) * w;
    rux[k] = uxs[segIdx] + (uxs[segIdx + 1] - uxs[segIdx]) * w;
    ruy[k] = uys[segIdx] + (uys[segIdx + 1] - uys[segIdx]) * w;
  }

  const dx = new Float32Array(nSteps);
  const dy = new Float32Array(nSteps);
  for (let k = 1; k < nSteps; k++) {
    dx[k] = rx[k] - rx[k - 1];
    dy[k] = ry[k] - ry[k - 1];
  }
  dx[0] = dx[1];
  dy[0] = dy[1];

  const cosT = new Float32Array(nSteps);
  const sinT = new Float32Array(nSteps);
  for (let k = 0; k < nSteps; k++) {
    const mag = Math.max(1e-6, Math.hypot(dx[k], dy[k]));
    cosT[k] = dx[k] / mag;
    sinT[k] = dy[k] / mag;
  }

  const cosDt = new Float32Array(nSteps);
  const sinDt = new Float32Array(nSteps);
  cosDt[0] = 1;
  sinDt[0] = 0;
  for (let k = 1; k < nSteps; k++) {
    cosDt[k] = Math.max(-1, Math.min(1, cosT[k - 1] * cosT[k] + sinT[k - 1] * sinT[k]));
    sinDt[k] = Math.max(-1, Math.min(1, cosT[k - 1] * sinT[k] - sinT[k - 1] * cosT[k]));
  }

  const posSpeeds = [];
  for (let k = 0; k < nSteps; k++) {
    if (rspeed[k] > 1e-6) posSpeeds.push(rspeed[k]);
  }
  posSpeeds.sort((a, b) => a - b);
  const medSpeed = posSpeeds.length > 0 ? percentileSorted(posSpeeds, 0.5) : 1.0;

  let uxMed = 0;
  let uyMed = 1;
  let dTheta = null;
  if (inFeatures >= 11 && hasShaft) {
    const sux = Array.from(rux).sort((a, b) => a - b);
    const suy = Array.from(ruy).sort((a, b) => a - b);
    uxMed = percentileSorted(sux, 0.5);
    uyMed = percentileSorted(suy, 0.5);
    dTheta = new Float32Array(nSteps);
    for (let k = 1; k < nSteps; k++) {
      const th0 = Math.atan2(rux[k - 1], ruy[k - 1]);
      const th1 = Math.atan2(rux[k], ruy[k]);
      let d = th1 - th0;
      if (d > Math.PI) d -= 2 * Math.PI;
      if (d < -Math.PI) d += 2 * Math.PI;
      dTheta[k] = Math.max(-2, Math.min(2, d * 5.0));
    }
    dTheta[0] = dTheta[1];
  }

  const F = inFeatures >= 11 ? 11 : 8;
  // Pad to padSteps (288) to match batched training SqueezeExcite1D/BN distribution!
  const tensorSteps = Math.max(nSteps, padSteps || nSteps);
  const data = new Float32Array(tensorSteps * F); // Zero-initialized tail
  for (let k = 0; k < nSteps; k++) {
    const base = k * F;
    data[base] = Math.max(-2, Math.min(2, dx[k] / H));
    data[base + 1] = Math.max(-2, Math.min(2, dy[k] / H));
    data[base + 2] = Math.max(-2.5, Math.min(2.5, (ry[k] - yMed) / H));
    data[base + 3] = cosT[k];
    data[base + 4] = sinT[k];
    data[base + 5] = cosDt[k];
    data[base + 6] = sinDt[k];
    data[base + 7] = Math.max(0, Math.min(3, Math.log1p(rspeed[k] / Math.max(1e-6, medSpeed)))) / 3;
    if (F >= 11 && hasShaft) {
      data[base + 8] = Math.max(-2, Math.min(2, (rux[k] - uxMed) * 4.0));
      data[base + 9] = Math.max(-2, Math.min(2, (ruy[k] - uyMed) * 4.0));
      data[base + 10] = dTheta[k];
    }
  }

  return {
    data,
    validSteps: nSteps,
    tensorSteps,
    validOutT: Math.floor((nSteps + 1) / 2),
    inFeatures: F,
  };
}

/**
 * Unpack zero-copy Float32Array [x, y, ux, uy, t, flags] (stride 6) and extract
 * 19-ch PenTop v4 features (raw lever-0 pen-top + unit 2D barrel + page pose).
 * ExportV4 detects padding dynamically, so no zero-padding tail is required.
 */
function extractV4FromPacked(packed, { yGain = 1.41, flat = false, maxSteps = 448 } = {}) {
  const rawN = Math.floor(packed.length / 6);
  if (rawN < 4) return null;

  const validIdx = [];
  for (let i = 0; i < rawN; i++) {
    const b = i * 6;
    const flags = packed[b + 5];
    if ((flags & 2) === 0 && Number.isFinite(packed[b]) && Number.isFinite(packed[b + 1])) {
      validIdx.push(i);
    }
  }
  const N = validIdx.length;
  if (N < 4) return null;

  const x = new Float64Array(N);
  const y = new Float64Array(N);
  const ux = new Float64Array(N);
  const uy = new Float64Array(N);
  const t = new Float64Array(N);
  let hasShaft = false;
  const t0 = packed[validIdx[0] * 6 + 4] || 0;

  for (let i = 0; i < N; i++) {
    const b = validIdx[i] * 6;
    x[i] = packed[b];
    y[i] = packed[b + 1];
    const uxi = packed[b + 2];
    const uyi = packed[b + 3];
    t[i] = ((packed[b + 4] || 0) - t0) / 1000;
    const flags = packed[b + 5];
    const validU = ((flags & 4) !== 0) || (Number.isFinite(uxi) && Number.isFinite(uyi) && (Math.abs(uxi) > 1e-6 || Math.abs(uyi - 1) > 1e-6));
    if (validU) hasShaft = true;
    ux[i] = Number.isFinite(uxi) ? uxi : 0;
    uy[i] = Number.isFinite(uyi) ? uyi : 1;
  }

  const out = extractV4(
    { x, y, ux: hasShaft ? ux : null, uy: hasShaft ? uy : null, t },
    { yGain, flat, maxSteps }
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

/** Integer-keyed hash table on typed arrays (much smaller than a Map of strings). Keys are >= 0. */
class IntTable {
  constructor(n) {
    let bits = 10;
    while (1 << bits < n * 2) bits++;
    this.mask = (1 << bits) - 1;
    this.shift = 32 - bits;
    this.keys = new Int32Array(1 << bits).fill(-1);
    this.vals = new Float64Array(1 << bits);
  }
  slot(k) {
    let i = Math.imul(k, -1640531527) >>> this.shift;
    while (this.keys[i] !== -1 && this.keys[i] !== k) i = (i + 1) & this.mask;
    return i;
  }
  set(k, v) {
    const i = this.slot(k);
    this.keys[i] = k;
    this.vals[i] = v;
  }
  /** Value, or undefined. */
  get(k) {
    const i = this.slot(k);
    return this.keys[i] === k ? this.vals[i] : undefined;
  }
}

const N_SYM = 39; // blank + 38 characters
const SPACE = 1;
const DECODER_DEFAULTS = {
  width: 48, alpha: 0.6, beta: 0, gamma: 1.5, temperature: 1.15, topK: 8, minLogProb: -6, blankSkip: -0.02, wordShare: 0.8, floor: 0.08,
  nbest: 8, leverSharpness: 4, entropyGateMin: 1.0, entropyRef: 0.75,
};

/**
 * Word list + character n-gram as one model that gives a probability to every character:
 *   P(word so far) = w * share of the word list that starts this way + (1 - w) * character n-gram (with a floor)
 */
class LineLanguageModel {
  constructor(lex, lm) {
    this.opts = { ...DECODER_DEFAULTS, ...(lm.decoder || {}) };
    this.order = lm.order;
    this.pow = Array.from({ length: 8 }, (_, i) => N_SYM ** i);
    const sym = {};
    [...lm.symbols].forEach((c, i) => (sym[c] = i + 1));
    this.sym = sym;
    this.size = lex.words.length;

    let letters = 0;
    for (const w of lex.words) letters += w.length;
    this.kid = new IntTable(Math.ceil(letters * 0.55));
    const mass = [0];
    const wordP = [0];
    lex.words.forEach((w, i) => {
      const p = Math.exp(lex.logp100[i] / 100);
      let n = 0;
      mass[0] += p;
      for (let j = 0; j < w.length; j++) {
        const k = n * N_SYM + sym[w[j]];
        n = this.kid.get(k);
        if (n === undefined) {
          n = mass.length;
          this.kid.set(k, n);
          mass.push(0);
          wordP.push(0);
        }
        mass[n] += p;
      }
      wordP[n] += p;
    });
    this.mass = Float64Array.from(mass);
    this.wordP = Float64Array.from(wordP);

    const code = new Uint8Array(128);
    for (let c = 33, i = 0; c < 127; c++) if (c !== 34 && c !== 92) code[c] = i++;
    this.prob = new IntTable(lm.entries);
    this.bow = new IntTable(lm.entries >> 1);
    const s = lm.trie;
    const ctx = [0];
    for (let i = 0; i < s.length; ) {
      const v = code[s.charCodeAt(i)];
      if (v === 76) {
        ctx.pop();
        i++;
        continue;
      }
      const inner = v >= 38;
      const key = ctx[ctx.length - 1] * N_SYM + (inner ? v - 38 : v) + 1;
      this.prob.set(key, -lm.step * code[s.charCodeAt(i + 1)]);
      i += 2;
      if (inner) {
        this.bow.set(key, -lm.step * code[s.charCodeAt(i)]);
        ctx.push(key);
        i++;
      }
    }
    this.setMix(this.opts.wordShare, this.opts.floor);
  }

  /** floor = share of plain "any character is possible", so names and odd spellings stay affordable */
  setMix(wordShare, floor) {
    this.w = wordShare;
    this.floor = floor;
    this.logRest = Math.log(1 - wordShare);
    this.lift = floor / (N_SYM - 1);
  }

  char(ctx, n, c) {
    return Math.log((1 - this.floor) * Math.exp(this.ngram(ctx, n, c)) + this.lift);
  }

  ngram(ctx, n, c) {
    let bo = 0;
    for (;;) {
      const p = this.prob.get(ctx * N_SYM + c);
      if (p !== undefined) return bo + p;
      if (n === 0) return bo - 9.2;
      bo += this.bow.get(ctx) || 0;
      n--;
      ctx %= this.pow[n];
    }
  }

  start() {
    return { ctx: SPACE, n: 1, node: 0, rest: this.logRest, paid: 0, d: 0 };
  }

  /** State after character c; `.d` is that character's log-probability. */
  step(st, c) {
    const rest = st.rest + this.char(st.ctx, st.n, c);
    let ctx = st.ctx * N_SYM + c;
    let n = st.n + 1;
    if (n > this.order - 1) {
      n = this.order - 1;
      ctx %= this.pow[n];
    }
    let node = st.node;
    if (c === SPACE) {
      const m = node >= 0 ? this.wordP[node] : 0;
      const tot = logSumExp2(m > 0 ? Math.log((this.w * m) / this.mass[0]) : -Infinity, rest);
      return { ctx, n, node: 0, rest: this.logRest, paid: 0, d: tot - st.paid };
    }
    if (node >= 0) {
      const k = this.kid.get(node * N_SYM + c);
      node = k === undefined ? -1 : k;
    }
    const tot = logSumExp2(node >= 0 ? Math.log((this.w * this.mass[node]) / this.mass[0]) : -Infinity, rest);
    return { ctx, n, node, rest, paid: tot, d: tot - st.paid };
  }

  textLogProb(text) {
    let st = this.start();
    let tot = 0;
    for (const ch of `${text} `) {
      st = this.step(st, this.sym[ch]);
      tot += st.d;
    }
    return tot;
  }
}

function greedyDecode(logProbs, T, C) {
  let out = '';
  let prev = 0;
  let confSum = 0;
  let confCount = 0;
  for (let t = 0; t < T; t++) {
    const off = t * C;
    let bestIdx = 0;
    let bestVal = logProbs[off];
    for (let c = 1; c < C; c++) {
      const v = logProbs[off + c];
      if (v > bestVal) {
        bestVal = v;
        bestIdx = c;
      }
    }
    if (bestIdx !== 0 && bestIdx !== prev) {
      out += vocab[bestIdx] || '';
      confSum += Math.exp(bestVal);
      confCount++;
    }
    prev = bestIdx;
  }
  return {
    text: out.trim(),
    confidence: confCount > 0 ? Math.round((confSum / confCount) * 100) : 0,
  };
}

function ctcConfidenceScore(logProbs, T, C) {
  let peakSum = 0;
  let nonBlank = 0;
  let entSum = 0;
  let nChars = 0;
  let prevId = 0;
  for (let t = 0; t < T; t++) {
    const off = t * C;
    let bestId = 0;
    let bestVal = logProbs[off];
    let ent = 0;
    for (let c = 0; c < C; c++) {
      const lp = logProbs[off + c];
      if (lp > bestVal) {
        bestVal = lp;
        bestId = c;
      }
      const p = Math.exp(lp);
      if (p > 1e-7) ent -= p * lp;
    }
    entSum += ent;
    if (bestId !== 0) {
      peakSum += Math.exp(bestVal);
      nonBlank++;
      if (bestId !== prevId) nChars++;
    }
    prevId = bestId;
  }
  if (nonBlank === 0) return -10;
  return peakSum / nonBlank - 0.35 * (entSum / Math.max(1, T)) + 0.015 * Math.min(nChars, 25);
}

/**
 * CTC prefix beam search over a tree of prefixes. Returns [{score, text}], best first.
 * Each prefix is one node, so paths that spell the same text always merge and share one language-model score.
 */
function beamNBest(logProbs, T, C, lm, over = {}) {
  const o = { ...(lm ? lm.opts : { ...DECODER_DEFAULTS, alpha: 0, gamma: 0 }), ...over };
  if (lm) lm.setMix(o.wordShare, o.floor);
  const { alpha, beta, gamma, width, entropyGateMin: entMin, entropyRef: entRef } = o;

  const x = new Float64Array(T * C);
  const frames = []; // skip near-certain blanks, but keep one before each group so double letters survive
  let prev = -2;
  for (let t = 0; t < T; t++) {
    const off = t * C;
    let m = -Infinity;
    for (let c = 0; c < C; c++) {
      const v = logProbs[off + c] / o.temperature;
      x[off + c] = v;
      if (v > m) m = v;
    }
    let z = 0;
    for (let c = 0; c < C; c++) z += Math.exp(x[off + c] - m);
    z = m + Math.log(z);
    for (let c = 0; c < C; c++) x[off + c] -= z;
    if (x[off] < o.blankSkip) {
      if (frames.length && t > prev + 1) frames.push(t - 1);
      frames.push(t);
      prev = t;
    }
  }

  const node = (par, c, st, lmSum, nw, nc, gsum = 0) => ({
    par, c, st, lm: lmSum, nw, nc, gsum, pb: -Infinity, pn: -Infinity, qb: -Infinity, qn: -Infinity, t: -1, kids: null, tot: 0,
  });
  const root = node(null, 0, lm ? lm.start() : null, 0, 0, 0, 0);
  root.pb = 0;
  let beams = [root];

  for (const t of frames) {
    const off = t * C;
    let g_t = 1.0;
    if (entMin < 1.0) {
      let ent = 0;
      for (let c = 0; c < C; c++) {
        const v = x[off + c];
        const p = Math.exp(v);
        if (p > 0) ent -= p * v;
      }
      let u = entRef > 0 ? ent / entRef : 1;
      if (u < 0) u = 0;
      else if (u > 1) u = 1;
      g_t = entMin + (1 - entMin) * u;
    }
    let ids = [];
    for (let c = 1; c < C; c++) if (x[off + c] >= o.minLogProb) ids.push(c);
    if (ids.length > o.topK) {
      ids.sort((a, b) => x[off + b] - x[off + a]);
      ids = ids.slice(0, o.topK);
    }
    const next = [];
    for (const n of beams) {
      const tot = logSumExp2(n.pb, n.pn);
      if (n.t !== t) {
        n.t = t;
        n.qb = -Infinity;
        n.qn = -Infinity;
        next.push(n);
      }
      n.qb = logSumExp2(n.qb, tot + x[off]);
      if (n.c) n.qn = logSumExp2(n.qn, n.pn + x[off + n.c]);
      for (const c of ids) {
        const src = c === n.c ? n.pb : tot;
        if (src === -Infinity || (c === SPACE && n.c <= SPACE)) continue;
        if (!n.kids) n.kids = new Map();
        let k = n.kids.get(c);
        if (!k) {
          const st = lm ? lm.step(n.st, c) : null;
          k = node(n, c, st, n.lm + (st ? st.d : 0) * g_t, n.nw + (c === SPACE ? 1 : 0), n.nc + 1, n.gsum + g_t);
          n.kids.set(c, k);
        }
        if (k.t !== t) {
          k.t = t;
          k.qb = -Infinity;
          k.qn = -Infinity;
          next.push(k);
        }
        k.qn = logSumExp2(k.qn, src + x[off + c]);
      }
    }
    for (const n of next) {
      n.pb = n.qb;
      n.pn = n.qn;
      n.tot = logSumExp2(n.pb, n.pn) + alpha * n.lm + beta * n.nw + gamma * n.nc;
    }
    next.sort((a, b) => b.tot - a.tot);
    for (let i = width; i < next.length; i++) {
      next[i].pb = -Infinity;
      next[i].pn = -Infinity;
    }
    beams = next.slice(0, width);
  }

  const out = beams.map((n) => {
    let lmSum = n.lm;
    let nw = n.nw;
    if (n.c > SPACE) {
      nw++; // close the last word
      if (lm) {
        const cg = entMin < 1.0 && n.nc > 0 ? n.gsum / n.nc : 1.0;
        lmSum += lm.step(n.st, SPACE).d * cg;
      }
    }
    let text = '';
    for (let y = n; y.par; y = y.par) text = vocab[y.c] + text;
    return { score: logSumExp2(n.pb, n.pn) + alpha * lmSum + beta * nw + gamma * n.nc, text: text.trim() };
  });
  return out.sort((a, b) => b.score - a.score);
}

function prefixBeamSearch(logProbs, T, C, lm, over) {
  return beamNBest(logProbs, T, C, lm, over)[0].text;
}

/** log P(text | reading), summed over every alignment (CTC forward algorithm). */
function ctcTextLogProb(logProbs, T, C, text, lm) {
  const lab = [0];
  for (const ch of text) lab.push(lm.sym[ch], 0);
  const S = lab.length;
  if (T === 0 || S > 2 * T + 1) return -Infinity;
  let a = new Float64Array(S).fill(-Infinity);
  let b = new Float64Array(S).fill(-Infinity);
  a[0] = logProbs[0];
  if (S > 1) a[1] = logProbs[lab[1]];
  for (let t = 1; t < T; t++) {
    const off = t * C;
    const lo = Math.max(0, S - 2 * (T - t));
    const hi = Math.min(S - 1, 2 * t + 1);
    if (lo > hi) return -Infinity;
    for (let s = lo; s <= hi; s++) {
      let v = a[s];
      if (s > 0) v = logSumExp2(v, a[s - 1]);
      if (s > 1 && s % 2 && lab[s] !== lab[s - 2]) v = logSumExp2(v, a[s - 2]);
      b[s] = v + logProbs[off + lab[s]];
    }
    [a, b] = [b, a];
  }
  return S > 1 ? logSumExp2(a[S - 1], a[S - 2]) : a[0];
}

/** Best text + beam score for one line: each candidate is scored by the LM plus weighted CTC score of every reading. */
function combineNBestWithScore(readings, nbests, weights, lm, o) {
  const use = weights.map((w, i) => (w > 0 ? i : -1)).filter((i) => i >= 0);
  if (use.length === 0) return { text: '', score: -Infinity };
  if (use.length === 1) {
    const top = nbests[use[0]][0];
    return { text: top.text, score: top.score };
  }
  const cands = new Set();
  for (const i of use) for (const c of nbests[i].slice(0, o.nbest)) if (c.text) cands.add(c.text);
  let best = '';
  let bestScore = -Infinity;
  for (const text of cands) {
    let s = o.alpha * lm.textLogProb(text) + o.beta * text.split(' ').length + o.gamma * text.length;
    for (const i of use) s += weights[i] * ctcTextLogProb(readings[i].lpData, readings[i].T, readings[i].C, text, lm);
    if (s > bestScore) {
      bestScore = s;
      best = text;
    }
  }
  return { text: best, score: bestScore };
}

function combineNBest(readings, nbests, weights, lm, o) {
  return combineNBestWithScore(readings, nbests, weights, lm, o).text;
}

/**
 * lines[i][k] = reading {lpData, T, C} of line i with lever k (null if it failed). Returns {texts, weights, lineScores, gamma}.
 * A lever is judged on the whole passage by its beam score per character; the pen and camera are the same for every line.
 * Good levers then vote together on each line, poor ones get no weight.
 */
function readPassage(lines, lm, over = {}) {
  const o = { ...lm.opts, ...over };
  const nb = lines.map((ln) => ln.map((r) => (r ? beamNBest(r.lpData, r.T, r.C, lm, over) : null)));
  const K = Math.max(0, ...lines.map((ln) => ln.length));
  const quality = [];
  for (let k = 0; k < K; k++) {
    let score = 0;
    let chars = 0;
    for (const ln of nb) {
      if (!ln[k] || ln[k][0].text.length === 0) continue;
      score += ln[k][0].score;
      chars += ln[k][0].text.length;
    }
    quality.push(chars > 0 ? score / chars : -Infinity);
  }
  const top = quality.length ? Math.max(...quality) : -Infinity;
  const sum = (a) => a.reduce((x, y) => x + y, 0);
  let w = quality.map((q) => (q > -Infinity ? Math.exp(o.leverSharpness * (q - top)) : 0));
  const all = sum(w);
  w = w.map((x) => (x >= 0.05 * all ? x : 0));
  const combined = lines.map((ln, i) => {
    const lw = w.map((x, k) => (nb[i][k] ? x : 0));
    const z = sum(lw);
    return combineNBestWithScore(ln, nb[i], z ? lw.map((x) => x / z) : lw, lm, o);
  });
  const texts = combined.map((c) => c.text);
  const lineScores = combined.map((c) => (Number.isFinite(c.score) ? c.score / Math.max(1, c.text.length) : null));
  const total = sum(w);
  const weights = total > 0 ? w.map((x) => x / total) : w.map(() => 1 / Math.max(1, K));
  return { texts, weights, lineScores, gamma: o.gamma };
}

// How the two models are read together (chosen on simulated dev lines). "both" in models/pentop-v4-stereo-meta.json overrides it; false turns it off.
const BOTH_DEFAULTS = {
  alpha: 0.5, beta: 0, gamma: 1.8, temperature: 1, wordShare: 0.5, floor: 0.75, entropyGateMin: 1, entropyRef: 0.75,
  nbest: 12, sharpness: 2, minScorePerChar: -0.3,
};

/** Log-probabilities at a higher temperature, normalised again. */
function tempered({ lpData, T, C }, temperature) {
  if (Math.abs(temperature - 1.0) < 1e-9) return { lpData, T, C };
  const out = new Float64Array(T * C);
  for (let t = 0; t < T; t++) {
    const off = t * C;
    let m = -Infinity;
    for (let c = 0; c < C; c++) {
      const v = lpData[off + c] / temperature;
      out[off + c] = v;
      if (v > m) m = v;
    }
    let z = 0;
    for (let c = 0; c < C; c++) z += Math.exp(out[off + c] - m);
    z = m + Math.log(z);
    for (let c = 0; c < C; c++) out[off + c] -= z;
  }
  return { lpData: out, T, C };
}

/**
 * One line read more than once (by two models, or offline from two takes). Each reading proposes its best sentences; each sentence is
 * scored by the language model plus how well it fits all readings. A reading that went badly (low beam score per character) gets less
 * say: equal shares made lines worse whenever one of the models could not follow the writer's hand.
 */
function combineReadings(list, lm, over = {}) {
  const o = { ...BOTH_DEFAULTS, ...over };
  const nbests = list.map((r) => beamNBest(r.lpData, r.T, r.C, lm, o));
  const quality = nbests.map((nb) => (nb[0].text.length > 0 ? nb[0].score / nb[0].text.length : -Infinity));
  const top = quality.length ? Math.max(...quality) : -Infinity;
  let weights = quality.map((q) => (q > -Infinity ? Math.exp(o.sharpness * (q - top)) : 0));
  const total = weights.reduce((a, b) => a + b, 0);
  const tw = o.totalWeight ?? 1;
  weights = total > 0 ? weights.map((w) => (w / total) * tw) : weights.map(() => tw / Math.max(1, weights.length));
  const best = combineNBestWithScore(list.map((r) => tempered(r, o.temperature)), nbests, weights, lm, o);
  return { ...best, weights };
}

function ensureLexiconLoaded() {
  if (languageModel) return Promise.resolve();
  if (!lexLoadingPromise) {
    lexLoadingPromise = (async () => {
      try {
        const [lexRes, lmRes] = await Promise.all([
          fetch(LEXICON_URL).catch(() => null),
          fetch(CHAR_LM_URL).catch(() => null),
        ]);
        if (lexRes?.ok && lmRes?.ok) {
          languageModel = new LineLanguageModel(await lexRes.json(), await lmRes.json());
        } else {
          lexLoadingPromise = null;
        }
      } catch {
        lexLoadingPromise = null;
      }
    })();
  }
  return lexLoadingPromise;
}

async function createSession(m) {
  return ort.InferenceSession.create(`/${m.modelFile.replace(/^\/+/, '')}`, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
}

async function releaseSession(s) {
  try {
    await s?.release();
  } catch {
    // Ignore release errors on older ORT builds
  }
}

async function releasePartner() {
  const p = partnerLoading;
  partnerLoading = null;
  if (!p) return;
  const helper = await p.catch(() => null);
  if (helper?.session) await releaseSession(helper.session);
}

/** The one-camera model, loaded once beside the two-camera model. Gives null when that is not possible. */
function loadPartner() {
  if (!partnerLoading) {
    const p = (async () => {
      try {
        const res = await fetch(META_URLS.mono);
        const m = res.ok ? await res.json() : null;
        if (!m || m.inFeatures < 19 || !vocab || m.vocab.join() !== vocab.join()) {
          if (partnerLoading === p) partnerLoading = null;
          return null;
        }
        const s = await createSession(m);
        if (partnerLoading !== p) {
          await releaseSession(s);
          return null;
        }
        return { meta: m, session: s };
      } catch (err) {
        console.warn('One-camera model not loaded, reading with the two-camera model alone:', err?.message || err);
        if (partnerLoading === p) partnerLoading = null;
        return null;
      }
    })();
    partnerLoading = p;
  }
  return partnerLoading;
}

async function initEngine({ loadLexicon = false, mode = 'mono' } = {}) {
  const reqMode = mode === 'stereo' ? 'stereo' : 'mono';
  if (!session || !meta || activeMode !== reqMode) {
    let targetMode = reqMode;
    let metaRes = await fetch(META_URLS[targetMode]).catch(() => null);
    if ((!metaRes || !metaRes.ok) && targetMode === 'stereo') {
      // Dedicated stereo ONNX not present yet: gracefully fall back to mono PenTop v4
      targetMode = 'mono';
      if (session && meta && activeMode === 'mono') {
        if (loadLexicon) await ensureLexiconLoaded();
        return {
          ok: true,
          meta,
          mode: activeMode,
          threads: ort?.env?.wasm?.numThreads || 1,
          crossOriginIsolated: Boolean(self.crossOriginIsolated),
          lexiconSize: languageModel?.size || 0,
        };
      }
      metaRes = await fetch(META_URLS.mono);
    }
    if (!metaRes || !metaRes.ok) {
      throw new Error(`Model metadata not found (${metaRes?.status || 'network'})`);
    }
    const nextMeta = await metaRes.json();

    if (!ort) {
      const ortMod = await import(ORT_MODULE_URL);
      ort = ortMod.default || ortMod;
      ort.env.wasm.wasmPaths = '/vendor/ort/';
      // Enable 2-4 WASM threads automatically when COOP/COEP cross-origin isolation is active!
      const hc = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 2 : 1;
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, Math.max(2, Math.floor(hc / 2))) : 1;
    }

    // Release the previous ONNX session BEFORE loading the next one, so that 8 GB laptops never hold a model they do not need
    await releaseSession(session);
    session = null;
    activeMode = null;
    await releasePartner();

    session = await createSession(nextMeta);
    meta = nextMeta;
    vocab = meta.vocab;
    activeMode = targetMode;
  }

  if (loadLexicon) await ensureLexiconLoaded();

  return {
    ok: true,
    meta,
    mode: activeMode,
    threads: ort?.env?.wasm?.numThreads || 1,
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
    lexiconSize: languageModel?.size || 0,
  };
}

async function runSingleCandidate(packed, stepRatio, maxSteps, inFeatures, padSteps, opts = {}) {
  const isStereoFeat =
    opts.stereoMode ||
    ((inFeatures === 12 || inFeatures === 18) && !opts.session && String(meta?.version || '').includes('stereo'));
  const featObj = isStereoFeat
    ? extractStereoFromPacked(
        packed,
        inFeatures === 18
          ? { zThreshMm: opts.zThreshMm ?? 1.0, maxSteps, inFeatures: 18 }
          : { zThreshMm: opts.zThreshMm ?? 1.0, maxSteps }
      )
    : inFeatures >= 19
      ? extractV4FromPacked(packed, {
          yGain: opts.yGain ?? 1.41,
          flat: Boolean(opts.flat),
          maxSteps,
        })
      : extractFromPacked(packed, stepRatio, maxSteps, inFeatures, padSteps);
  if (!featObj) return null;
  const inputTensor = new ort.Tensor('float32', featObj.data, [1, featObj.tensorSteps, featObj.inFeatures]);
  let outputs = null;
  try {
    outputs = await (opts.session || session).run({ features: inputTensor }, ['log_probs']);
  } finally {
    inputTensor.dispose();
  }
  const lpTensor = outputs.log_probs;
  const C = lpTensor.dims[2];
  const validT = Math.min(lpTensor.dims[1], featObj.validOutT);
  // Copy compact valid slice and immediately dispose ONNX backing buffer!
  const lpSlice = new Float32Array(lpTensor.data.subarray(0, validT * C));
  lpTensor.dispose();
  return { lpData: lpSlice, T: validT, C };
}

async function decodeLines({ lineCandidates, useLexicon, yGain = 1.41, flat = false, zThreshMm = 1.0, mode = null }) {
  const wantMode = mode === 'stereo' ? 'stereo' : mode === 'mono' ? 'mono' : activeMode || 'mono';
  if (!session || activeMode !== wantMode) await initEngine({ loadLexicon: useLexicon, mode: wantMode });
  else if (useLexicon && !languageModel) await ensureLexiconLoaded();

  const t0 = performance.now();
  const isStereo = activeMode === 'stereo' && (meta?.inFeatures === 12 || meta?.inFeatures === 18);
  const stepRatio = meta?.stepRatio ?? (isStereo ? 0.16 : 0.19);
  const inFeatures = meta?.inFeatures ?? 11;
  const maxSteps = meta?.maxSteps ?? (inFeatures >= 19 || isStereo ? 448 : 288);
  const padSteps = meta?.padSteps ?? (inFeatures >= 19 || isStereo ? 0 : 288);

  // Read every line with every candidate configuration (levers for v3, or dual pose for v4 Deep Read).
  // readPassage() then judges each candidate on the whole passage and fuses N-best hypotheses.
  const readings = [];
  let mainError = null;
  for (const job of lineCandidates) {
    const row = [];
    for (const cand of job.candidates) {
      try {
        row.push(
          await runSingleCandidate(cand.packed, stepRatio, maxSteps, inFeatures, padSteps, {
            yGain: cand.yGain ?? yGain,
            flat: cand.flat !== undefined ? Boolean(cand.flat) : Boolean(flat),
            zThreshMm: cand.zThreshMm ?? zThreshMm,
            stereoMode: isStereo,
          })
        );
      } catch (err) {
        if (!job.cam1) throw err;
        mainError = err; // camera 1 alone may still read the line
        row.push(null);
      }
    }
    readings.push(row);
  }
  // Two-camera lines: the one-camera model reads camera 1 too
  const second = lineCandidates.map(() => null);
  let partnerVersion = null;
  const both = { ...BOTH_DEFAULTS, ...(meta?.both || {}) };
  if (isStereo && useLexicon && languageModel && meta?.both !== false && lineCandidates.some((job) => job.cam1)) {
    const helper = await loadPartner();
    partnerVersion = helper?.meta.version;
    for (let i = 0; helper && i < lineCandidates.length; i++) {
      const c = lineCandidates[i].cam1;
      if (!c) continue;
      try {
        const m = helper.meta;
        second[i] = await runSingleCandidate(c.packed, m.stepRatio ?? 0.19, m.maxSteps ?? 448, m.inFeatures, 0, {
          yGain: c.yGain, flat: Boolean(c.flat), session: helper.session,
        });
      } catch (err) {
        console.warn('Camera 1 reading failed, using the two-camera reading alone:', err?.message || err);
      }
    }
  }
  if (mainError && readings.some((row, i) => !row.some(Boolean) && !second[i])) throw mainError;
  const levers = (lineCandidates[0]?.candidates || []).map((c) => c.leverPx);
  let weights = levers.map(() => 1 / levers.length);
  let texts = null;
  let lineScores = null;
  const decoderOver = meta?.decoder || {};
  if (useLexicon && languageModel) {
    // With one lever, lines that both models read are decided below; with several, the levers are judged on the whole passage first
    const alone = readings.map((_, i) => i).filter((i) => readings[i].some(Boolean) && (levers.length > 1 || !second[i]));
    texts = [];
    lineScores = [];
    if (alone.length) {
      const r = readPassage(alone.map((i) => readings[i]), languageModel, decoderOver);
      weights = r.weights;
      alone.forEach((i, k) => { texts[i] = r.texts[k]; lineScores[i] = r.lineScores[k]; });
    }
  } else if (levers.length > 1) {
    // Greedy mode has no beam score: use the network's own confidence, summed over the passage
    const conf = levers.map((_, k) => readings.reduce((x, row) => x + (row[k] ? ctcConfidenceScore(row[k].lpData, row[k].T, row[k].C) : -10), 0));
    weights = conf.map((c) => (c === Math.max(...conf) ? 1 : 0));
  }
  const bestLever = weights.indexOf(Math.max(...weights));
  const shares = lineCandidates.map(() => null); // [two-camera model, one-camera model]
  for (let i = 0; i < lineCandidates.length; i++) {
    const main = readings[i][bestLever] || readings[i].find(Boolean);
    if (!second[i]) continue;
    if (!main) {
      readings[i][bestLever] = second[i]; // the two-camera reading failed: camera 1 alone
      const nb = beamNBest(second[i].lpData, second[i].T, second[i].C, languageModel, both)[0];
      texts[i] = nb.text; lineScores[i] = nb.text ? nb.score / nb.text.length : null; shares[i] = [0, 1];
      continue;
    }
    const r = combineReadings([main, second[i]], languageModel, both);
    if (!r.text) continue;
    texts[i] = r.text; lineScores[i] = r.score / r.text.length; shares[i] = r.weights;
  }

  const lineResults = [];
  let confSum = 0;
  let confLines = 0;
  const aloneLimit = Number.isFinite(meta?.minScorePerChar) ? meta.minScorePerChar : -0.4;
  let limitWeightedSum = 0;
  let scoreWeightedSum = 0;
  let scoreCharTotal = 0;

  for (let i = 0; i < lineCandidates.length; i++) {
    let out = readings[i][bestLever] || readings[i].find(Boolean);
    if (!out) continue;
    if (shares[i] && shares[i][1] > 0.5) out = second[i]; // "raw" and confidence come from the reading with more say
    const greedy = greedyDecode(out.lpData, out.T, out.C);
    const textOut = ((texts && texts[i]) || greedy.text).toUpperCase();
    const rawOut = greedy.text.toUpperCase();
    const bScore = lineScores && Number.isFinite(lineScores[i]) ? Number(lineScores[i].toFixed(3)) : null;

    if (textOut) {
      lineResults.push({
        lineNumber: lineCandidates[i].lineNumber,
        text: textOut,
        rawText: rawOut,
        confidence: greedy.confidence,
        beamScorePerChar: bScore,
        ...(shares[i] ? { modelShares: { stereo: Number(shares[i][0].toFixed(3)), mono: Number(shares[i][1].toFixed(3)) } } : {}),
      });
      confSum += greedy.confidence;
      confLines++;
      if (bScore !== null) {
        scoreWeightedSum += bScore * textOut.length;
        limitWeightedSum += (shares[i] ? both.minScorePerChar : aloneLimit) * textOut.length;
        scoreCharTotal += textOut.length;
      }
    }
  }

  const elapsedMs = Math.round(performance.now() - t0);
  const fullText = lineResults.map((l) => l.text).join('\n');
  const fullRaw = lineResults.map((l) => l.rawText).join('\n');
  const words = fullText ? fullText.split(/\s+/).filter(Boolean).length : 0;
  const meanConf = confLines > 0 ? Math.round(confSum / confLines) : 0;
  const beamScorePerChar = scoreCharTotal > 0 ? Number((scoreWeightedSum / scoreCharTotal).toFixed(3)) : null;
  // Warn when the beam score per character is under the model's limit. Measured on simulated dev lines of real words (1,050 v4,
  // 1,200 v5): -0.4 warns on 63% / 56% of lines with over 20% wrong letters and 95-96% of those with over 40%, and on 6% / 4% of good
  // ones. The scale depends on the decoder settings, so measure again after changing them. Greedy mode has no beam score.
  // Lines read with both models are scored on another scale and have their own limit.
  const usedBoth = shares.some(Boolean);
  const minScore = scoreCharTotal > 0 ? limitWeightedSum / scoreCharTotal : -Infinity;
  const lowConfidence = !fullText || meanConf < 55 || (beamScorePerChar !== null && beamScorePerChar < minScore);

  return {
    engine: 'neural-ctc',
    modelMode: activeMode || 'mono',
    modelVersion: usedBoth ? `${meta?.version} + ${partnerVersion}` : meta?.version || null,
    bothModels: usedBoth,
    workerOffloaded: true,
    threads: ort?.env?.wasm?.numThreads || 1,
    lexiconSize: languageModel?.size || 0,
    text: fullText,
    rawText: fullRaw,
    confidence: meanConf,
    beamScorePerChar,
    lowConfidence,
    lineResults,
    wordCount: words,
    charCount: fullText.replace(/\s+/g, '').length,
    elapsedMs,
    autoLeverPx: levers.length > 1 ? levers[bestLever] : null,
    leverWeights: levers.map((px, k) => ({ px, weight: Number(weights[k].toFixed(3)) })),
  };
}

let msgQueue = Promise.resolve();

self.addEventListener('message', (ev) => {
  const { id, type, payload } = ev.data || {};
  msgQueue = msgQueue.then(async () => {
    try {
      if (type === 'init') {
        const info = await initEngine(payload || {});
        self.postMessage({ id, ok: true, result: info });
        if (payload?.both && activeMode === 'stereo' && languageModel && meta?.both !== false) loadPartner(); // so that the first line does not wait for it
      } else if (type === 'decode') {
        const res = await decodeLines(payload);
        self.postMessage({ id, ok: true, result: res });
      } else if (type === 'releasePartner') {
        await releasePartner();
        self.postMessage({ id, ok: true, result: { ok: true } });
      } else {
        throw new Error(`Unknown worker command: ${type}`);
      }
    } catch (err) {
      self.postMessage({ id, ok: false, error: err?.message || String(err) });
    }
  });
});
