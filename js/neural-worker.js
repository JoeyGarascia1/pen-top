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
const WORD_LM_URL = '/models/wordlm.bin';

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
const DIGIT_LO = 28; // '0'
const DIGIT_HI = 37; // '9'
const BOS_WID = 0; // <s>
const NUM_WID = 1; // <NUM>
const P_NUM = 0.015; // Total IV prior mass for 1-6 digit numbers
const Q_NUM = 0.62; // Geometric continuation ratio per extra digit
const NUM_MAX_LEN = 6; // Max digits modeled by <NUM> (7+ falls back to char n-gram)
const ONE_MINUS_P_NUM = 1.0 - P_NUM;

const NUM_PREF_MASS = new Float64Array(NUM_MAX_LEN + 1);
const NUM_SUB_LOGP = new Float64Array(NUM_MAX_LEN + 1).fill(-Infinity);
const NUM_UNI_LOGP = new Float64Array(NUM_MAX_LEN + 1).fill(-Infinity);
for (let k = 1; k <= NUM_MAX_LEN; k++) {
  NUM_PREF_MASS[k] = P_NUM * Math.pow(Q_NUM, k - 1) * Math.pow(0.1, k);
  NUM_SUB_LOGP[k] = Math.log((1.0 - Q_NUM) * Math.pow(Q_NUM, k - 1) * Math.pow(0.1, k));
  NUM_UNI_LOGP[k] = Math.log(P_NUM) + NUM_SUB_LOGP[k];
}

const DECODER_DEFAULTS = {
  width: 48, alpha: 0.6, beta: 0, gamma: 1.5, temperature: 1.15, topK: 8, minLogProb: -6, blankSkip: -0.02,
  wordShare: 0.8, floor: 0.08, bigramWeight: 0.0, eosWeight: 0.0,
  nbest: 8, leverSharpness: 4, entropyGateMin: 1.0, entropyRef: 0.75,
};

/**
 * Browser-native CSR Modified Kneser-Ney word bigram LM (`models/wordlm.bin`, magic `PTWLM001`).
 *
 * Binary little-endian layout (mirrors `ml/build_wordlm.py` and `ml/beam_search.py` exactly):
 *   [0..7]   magic "PTWLM001"
 *   [8..11]  uint32 vocabSize (V; 0=<s>, 1=<NUM>, 2..V-1=lexicon words)
 *   [12..15] uint32 numBigrams (M)
 *   [16..19] float32 quantStep
 *   [20..23] uint32 strBytes
 *   [24..]   uint8[V] uniLogP | uint8[V] bow | 0..3B pad (4B align)
 *            uint32[V+1] rowPtr | uint16[M] colWid | uint8[M] biLogP | utf8[strBytes] vocabStrings
 *
 * `vocabStrings` is decoded once at init to build `nodeToWid` and immediately dropped so only
 * the compact typed arrays stay in worker RAM.
 */
class WordBigramLM {
  constructor(rawBuf) {
    if (!rawBuf || rawBuf.byteLength < 24) throw new Error('Invalid wordlm.bin buffer');
    const dv = new DataView(rawBuf);
    let magic = '';
    for (let i = 0; i < 8; i++) magic += String.fromCharCode(dv.getUint8(i));
    if (magic !== 'PTWLM001' && magic !== 'PTWLM002') throw new Error(`Invalid wordlm.bin magic: ${magic}`);
    const hasEos = magic === 'PTWLM002';
    const vocabSize = dv.getUint32(8, true);
    const numBigrams = dv.getUint32(12, true);
    const step = dv.getFloat32(16, true);
    const strBytes = dv.getUint32(20, true);

    const uniOff = 24;
    const bowOff = uniOff + vocabSize;
    const eosOff = hasEos ? bowOff + vocabSize : -1;
    const rowPtrOff = hasEos ? (eosOff + vocabSize + 3) & ~3 : (bowOff + vocabSize + 3) & ~3;
    const colWidOff = rowPtrOff + 4 * (vocabSize + 1);
    const biOff = colWidOff + 2 * numBigrams;
    const strOff = biOff + numBigrams;
    if (strOff + strBytes > rawBuf.byteLength) throw new Error('Truncated wordlm.bin payload');

    this.vocabSize = vocabSize;
    this.numBigrams = numBigrams;
    this.step = step;

    const strView = new Uint8Array(rawBuf, strOff, strBytes);
    this._vocabTmp = new TextDecoder('utf-8').decode(strView).split('\n');

    // Copy only the numeric CSR prefix so the trailing vocab string table can be GC'd right away
    const keepBuf = rawBuf.slice(0, strOff);
    this.uniQ = new Uint8Array(keepBuf, uniOff, vocabSize);
    this.bowQ = new Uint8Array(keepBuf, bowOff, vocabSize);
    this.eosQ = hasEos ? new Uint8Array(keepBuf, eosOff, vocabSize) : null;
    this.rowPtr = new Uint32Array(keepBuf, rowPtrOff, vocabSize + 1);
    this.colWid = new Uint16Array(keepBuf, colWidOff, numBigrams);
    this.biQ = new Uint8Array(keepBuf, biOff, numBigrams);

    // Exact integer-histogram median of eosQ[1..V-1] so line-end OOV (-1) gets neutral EOS log-prob (not 0.0)
    let eosOovQ = 0;
    if (this.eosQ && vocabSize > 1) {
      const hist = new Uint32Array(256);
      for (let i = 1; i < vocabSize; i++) hist[this.eosQ[i]]++;
      const target = (vocabSize - 1) >> 1;
      let acc = 0;
      for (let q = 0; q < 256; q++) {
        acc += hist[q];
        if (acc > target) {
          eosOovQ = q;
          break;
        }
      }
    }
    this.eosOovQ = eosOovQ;
  }

  popVocab() {
    const v = this._vocabTmp || [];
    this._vocabTmp = null;
    return v;
  }

  eosLogProb(lastWid) {
    if (!this.eosQ || lastWid === 0) return 0.0;
    if (lastWid < 0 || lastWid >= this.vocabSize) return -this.step * this.eosOovQ;
    return -this.step * this.eosQ[lastWid];
  }

  logProb(prevWid, curWid) {
    if (curWid < 1 || curWid >= this.vocabSize) return -Infinity;
    if (prevWid < 0 || prevWid >= this.vocabSize) {
      return -this.step * this.uniQ[curWid];
    }
    let lo = this.rowPtr[prevWid];
    let hi = this.rowPtr[prevWid + 1] - 1;
    const colWid = this.colWid;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const w = colWid[mid];
      if (w === curWid) return -this.step * this.biQ[mid];
      if (w < curWid) lo = mid + 1;
      else hi = mid - 1;
    }
    return -this.step * (this.bowQ[prevWid] + this.uniQ[curWid]);
  }
}

/**
 * Word list + 0-KB geometric <NUM> + character n-gram + optional CSR word bigram LM:
 *   P(word so far) = w * (lexicon trie + <NUM>) + (1 - w) * character n-gram (with a floor)
 * Mirrors `ml/beam_search.py:WordLexicon` bit-for-bit.
 */
class LineLanguageModel {
  constructor(lex, lm, wordlmBuf = null) {
    this.opts = { ...DECODER_DEFAULTS, ...(lm.decoder || {}) };
    this.order = lm.order;
    this.pow = Array.from({ length: 8 }, (_, i) => N_SYM ** i);
    const sym = {};
    const symCode = new Int8Array(128).fill(-1);
    for (let i = 0; i < lm.symbols.length; i++) {
      const ch = lm.symbols[i];
      sym[ch] = i + 1;
      const cc = ch.charCodeAt(0);
      if (cc < 128) symCode[cc] = i + 1;
    }
    this.sym = sym;
    this.symCode = symCode;
    this.size = lex.words.length;

    let letters = 0;
    for (let i = 0; i < lex.words.length; i++) letters += lex.words[i].length;
    const estNodes = Math.max(256, Math.ceil(letters * 0.58));
    this.kid = new IntTable(estNodes);
    let mass = new Float64Array(estNodes);
    let wordP = new Float64Array(estNodes);
    let nodeCount = 1;
    const words = lex.words;
    const logp100 = lex.logp100;
    const wordNodes = new Int32Array(words.length).fill(-1);
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      const wl = w.length;
      if (wl === 0) continue;
      let allDigit = true;
      for (let j = 0; j < wl; j++) {
        const cc = w.charCodeAt(j);
        if (cc < 48 || cc > 57) { allDigit = false; break; }
      }
      if (allDigit) continue; // disjoint from geometric <NUM> state
      const p = Math.exp(logp100[i] / 100);
      let n = 0;
      mass[0] += p;
      for (let j = 0; j < wl; j++) {
        const cc = w.charCodeAt(j);
        const cid = cc < 128 ? symCode[cc] : -1;
        if (cid < 0) {
          n = -1;
          break;
        }
        const k = n * N_SYM + cid;
        let nxt = this.kid.get(k);
        if (nxt === undefined) {
          nxt = nodeCount++;
          if (nodeCount > mass.length) {
            const grownM = new Float64Array(mass.length * 2);
            grownM.set(mass);
            mass = grownM;
            const grownW = new Float64Array(wordP.length * 2);
            grownW.set(wordP);
            wordP = grownW;
          }
          this.kid.set(k, nxt);
        }
        n = nxt;
        mass[n] += p;
      }
      if (n >= 0) {
        wordP[n] += p;
        wordNodes[i] = n;
      }
    }
    this.mass = mass.subarray(0, nodeCount);
    this.wordP = wordP.subarray(0, nodeCount);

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

    this.wordlm = null;
    this.bigramSize = 0;
    this.nodeToWid = new Int32Array(this.mass.length).fill(-1);
    if (wordlmBuf) {
      try {
        const wlm = new WordBigramLM(wordlmBuf);
        const vocabList = wlm.popVocab();
        // Fast path: when wordlm.bin vocab matches lex.words in order, skip the 2nd full trie walk!
        let aligned = vocabList.length === words.length + 2;
        if (aligned) {
          for (let i = 0; i < words.length; i += Math.max(1, words.length >> 8)) {
            if (vocabList[i + 2] !== words[i]) { aligned = false; break; }
          }
          if (aligned && words.length > 0 && vocabList[words.length + 1] !== words[words.length - 1]) aligned = false;
        }
        if (aligned) {
          for (let i = 0; i < words.length; i++) {
            const n = wordNodes[i];
            if (n >= 0 && this.wordP[n] > 0) this.nodeToWid[n] = i + 2;
          }
        } else {
          for (let wid = 2; wid < vocabList.length; wid++) {
            const w = vocabList[wid];
            let n = 0;
            for (let j = 0; j < w.length; j++) {
              const cc = w.charCodeAt(j);
              const cid = cc < 128 ? symCode[cc] : -1;
              if (cid < 0) { n = -1; break; }
              const nxt = this.kid.get(n * N_SYM + cid);
              if (nxt === undefined) { n = -1; break; }
              n = nxt;
            }
            if (n >= 0 && this.wordP[n] > 0) this.nodeToWid[n] = wid;
          }
        }
        this.wordlm = wlm;
        this.bigramSize = wlm.numBigrams;
      } catch (err) {
        console.warn('Failed to parse wordlm.bin, falling back to unigram LM:', err?.message || err);
      }
    }

    this.setMix(this.opts.wordShare, this.opts.floor, this.opts.bigramWeight ?? 0, this.opts.eosWeight ?? 0);
  }

  /** floor = share of plain "any character is possible", so names and odd spellings stay affordable */
  setMix(wordShare, floor, bigramWeight = 0, eosWeight = 0) {
    this.w = wordShare;
    this.logW = wordShare > 0 ? Math.log(wordShare) : -Infinity;
    this.floor = floor;
    this.logRest = wordShare < 1 ? Math.log(1 - wordShare) : -Infinity;
    this.lift = floor / (N_SYM - 1);
    this.biW = this.wordlm && bigramWeight > 0 ? Math.min(1.0, bigramWeight) : 0.0;
    this.eosW = this.wordlm?.eosQ && eosWeight > 0 ? eosWeight : 0.0;
  }

  eosBonus(lastWid) {
    if (this.eosW <= 0 || lastWid === 0) return 0.0;
    return this.eosW * this.wordlm.eosLogProb(lastWid);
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

  wordId(word) {
    if (/^[0-9]{1,6}$/.test(word)) return NUM_WID;
    let n = 0;
    for (let j = 0; j < word.length; j++) {
      const cid = this.sym[word[j]];
      if (cid === undefined) return -1;
      const nxt = this.kid.get(n * N_SYM + cid);
      if (nxt === undefined) return -1;
      n = nxt;
    }
    return n >= 0 && this.wordP[n] > 0 ? this.nodeToWid[n] : -1;
  }

  start(initPrevWid = BOS_WID) {
    return { ctx: SPACE, n: 1, node: 0, numLen: 0, prevWid: initPrevWid, rest: this.logRest, paid: 0, d: 0 };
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
    let numLen = st.numLen;
    const prevWid = st.prevWid;

    if (c === SPACE) {
      let lexBranch = -Infinity;
      let curWid = -1;
      if (numLen >= 1) {
        curWid = NUM_WID;
        const logpUni = NUM_UNI_LOGP[numLen];
        let logpWord = logpUni;
        if (this.biW >= 1.0) {
          logpWord = this.wordlm.logProb(prevWid, NUM_WID) + NUM_SUB_LOGP[numLen];
        } else if (this.biW > 0.0) {
          const logpBi = this.wordlm.logProb(prevWid, NUM_WID) + NUM_SUB_LOGP[numLen];
          logpWord = (1.0 - this.biW) * logpUni + this.biW * logpBi;
        }
        if (this.logW > -Infinity) lexBranch = this.logW + logpWord;
      } else if (node >= 0 && this.wordP[node] > 0) {
        curWid = this.nodeToWid[node];
        const logpUni = Math.log((ONE_MINUS_P_NUM * this.wordP[node]) / this.mass[0]);
        let logpWord = logpUni;
        if (this.biW >= 1.0 && curWid >= 2) {
          logpWord = this.wordlm.logProb(prevWid, curWid);
        } else if (this.biW > 0.0 && curWid >= 2) {
          const logpBi = this.wordlm.logProb(prevWid, curWid);
          logpWord = (1.0 - this.biW) * logpUni + this.biW * logpBi;
        }
        if (this.logW > -Infinity) lexBranch = this.logW + logpWord;
      }
      const tot = logSumExp2(lexBranch, rest);
      return { ctx, n, node: 0, numLen: 0, prevWid: curWid, rest: this.logRest, paid: 0, d: tot - st.paid };
    }

    // Non-space character
    if (c >= DIGIT_LO && c <= DIGIT_HI && numLen >= 0 && numLen < NUM_MAX_LEN) {
      numLen = numLen + 1;
    } else {
      numLen = -1;
    }
    if (node >= 0) {
      const k = this.kid.get(node * N_SYM + c);
      node = k === undefined ? -1 : k;
    }
    let ivMass = 0.0;
    if (node >= 0) ivMass += (ONE_MINUS_P_NUM * this.mass[node]) / this.mass[0];
    if (numLen >= 1) ivMass += NUM_PREF_MASS[numLen];
    const lexBranch = ivMass > 0.0 && this.logW > -Infinity ? this.logW + Math.log(ivMass) : -Infinity;
    const tot = logSumExp2(lexBranch, rest);
    return { ctx, n, node, numLen, prevWid, rest, paid: tot, d: tot - st.paid };
  }

  textLogProb(text) {
    let st = this.start();
    let tot = 0;
    for (const ch of `${text} `) {
      const id = this.sym[ch];
      if (id === undefined) continue;
      st = this.step(st, id);
      tot += st.d;
    }
    tot += this.eosBonus(st.prevWid);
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
 * CTC prefix beam search over a tree of prefixes. Returns [{score, text}], deduplicated by trimmed text, best first.
 * Each prefix is one node, so paths that spell the same text always merge and share one language-model score.
 */
function beamNBest(logProbs, T, C, lm, over = {}) {
  const o = { ...(lm ? lm.opts : { ...DECODER_DEFAULTS, alpha: 0, gamma: 0 }), ...over };
  if (lm) lm.setMix(o.wordShare, o.floor, o.bigramWeight ?? 0, o.eosWeight ?? 0);
  const { alpha, beta, gamma, width, entropyGateMin: entMin, entropyRef: entRef } = o;
  const initPrevWid = o.initPrevWid ?? BOS_WID;

  const x = new Float64Array(T * C);
  const frames = []; // skip near-certain blanks, but keep one before each group so double letters survive
  const kept = new Uint8Array(T);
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
      if (frames.length && t > prev + 1) {
        frames.push(t - 1);
        kept[t - 1] = 1;
      }
      frames.push(t);
      kept[t] = 1;
      prev = t;
    }
  }
  let skippedBlankLp = 0;
  if (frames.length < T) {
    for (let t = 0; t < T; t++) {
      if (!kept[t]) skippedBlankLp += x[t * C];
    }
  }

  // Intrusive firstKid / nextSib child links eliminate all per-node Map allocations (0.0 parity drift).
  const node = (par, c, st, lmSum, nw, nc, gsum = 0) => ({
    par, c, st, lm: lmSum, nw, nc, gsum, pb: -Infinity, pn: -Infinity, qb: -Infinity, qn: -Infinity, t: -1, firstKid: null, nextSib: null, tot: 0,
  });
  const root = node(null, 0, lm ? lm.start(initPrevWid) : null, 0, 0, 0, 0);
  root.pb = 0;
  let beams = [root];
  const topK = o.topK;
  const minLogProb = o.minLogProb;
  const topIds = new Int32Array(topK);
  const topVals = new Float64Array(topK);

  for (let fi = 0; fi < frames.length; fi++) {
    const t = frames[fi];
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
    // Fixed topK insertion select (tie-break by smaller c, matching Python's stable sort!)
    let idCount = 0;
    for (let c = 1; c < C; c++) {
      const v = x[off + c];
      if (v < minLogProb) continue;
      if (idCount < topK) {
        let j = idCount++;
        while (j > 0 && (v > topVals[j - 1] || (v === topVals[j - 1] && c < topIds[j - 1]))) {
          topVals[j] = topVals[j - 1];
          topIds[j] = topIds[j - 1];
          j--;
        }
        topVals[j] = v;
        topIds[j] = c;
      } else if (v > topVals[topK - 1] || (v === topVals[topK - 1] && c < topIds[topK - 1])) {
        let j = topK - 1;
        while (j > 0 && (v > topVals[j - 1] || (v === topVals[j - 1] && c < topIds[j - 1]))) {
          topVals[j] = topVals[j - 1];
          topIds[j] = topIds[j - 1];
          j--;
        }
        topVals[j] = v;
        topIds[j] = c;
      }
    }
    const next = [];
    for (let bi = 0; bi < beams.length; bi++) {
      const n = beams[bi];
      const tot = logSumExp2(n.pb, n.pn);
      if (n.t !== t) {
        n.t = t;
        n.qb = -Infinity;
        n.qn = -Infinity;
        next.push(n);
      }
      n.qb = logSumExp2(n.qb, tot + x[off]);
      if (n.c) n.qn = logSumExp2(n.qn, n.pn + x[off + n.c]);
      for (let ii = 0; ii < idCount; ii++) {
        const c = topIds[ii];
        const src = c === n.c ? n.pb : tot;
        if (src === -Infinity || (c === SPACE && n.c <= SPACE)) continue;
        let k = n.firstKid;
        while (k !== null && k.c !== c) k = k.nextSib;
        if (k === null) {
          const st = lm ? lm.step(n.st, c) : null;
          k = node(n, c, st, n.lm + (st ? st.d : 0) * g_t, n.nw + (c === SPACE ? 1 : 0), n.nc + 1, n.gsum + g_t);
          k.nextSib = n.firstKid;
          n.firstKid = k;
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
    for (let ni = 0; ni < next.length; ni++) {
      const n = next[ni];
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

  const bestByText = new Map();
  for (const n of beams) {
    let lmSum = n.lm;
    let nw = n.nw;
    let endSt = n.st;
    const cg = entMin < 1.0 && n.nc > 0 ? n.gsum / n.nc : 1.0;
    if (n.c > SPACE) {
      nw++; // close the last word
      if (lm) {
        endSt = lm.step(n.st, SPACE);
        lmSum += endSt.d * cg;
      }
    }
    if (lm && endSt) {
      lmSum += lm.eosBonus(endSt.prevWid) * cg;
    }
    // Exclude trailing SPACE from character bonus so "hello " never earns +gamma over "hello"
    const effNc = n.c === SPACE ? n.nc - 1 : n.nc;
    let text = '';
    for (let y = n; y.par; y = y.par) text = vocab[y.c] + text;
    text = text.trim();
    const score = logSumExp2(n.pb, n.pn) + skippedBlankLp + alpha * lmSum + beta * nw + gamma * effNc;
    const prevBest = bestByText.get(text);
    if (prevBest === undefined || score > prevBest) bestByText.set(text, score);
  }
  const out = [];
  for (const [text, score] of bestByText.entries()) out.push({ score, text });
  return out.sort((a, b) => (b.score - a.score) || (a.text < b.text ? -1 : a.text > b.text ? 1 : 0));
}

function prefixBeamSearch(logProbs, T, C, lm, over) {
  return beamNBest(logProbs, T, C, lm, over)[0].text;
}

/** log P(text | reading), summed over every alignment (CTC forward algorithm). */
function ctcTextLogProb(logProbs, T, C, text, lm) {
  const lab = [0];
  for (const ch of text) {
    const id = lm.sym[ch];
    if (id === undefined) continue;
    lab.push(id, 0);
  }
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

/** Best text + beam score + scored N-best list for one line. */
function combineNBestWithScore(readings, nbests, weights, lm, o) {
  const use = weights.map((w, i) => (w > 0 ? i : -1)).filter((i) => i >= 0);
  if (use.length === 0) return { text: '', score: -Infinity, nbest: [] };
  if (use.length === 1) {
    const list = nbests[use[0]] || [];
    const top = list[0] || { text: '', score: -Infinity };
    return { text: top.text, score: top.score, nbest: list.slice(0, 24) };
  }
  lm.setMix(o.wordShare, o.floor, o.bigramWeight ?? 0, o.eosWeight ?? 0);
  const cands = new Set();
  for (const i of use) for (const c of nbests[i].slice(0, o.nbest)) if (c.text) cands.add(c.text);
  let best = '';
  let bestScore = -Infinity;
  const scored = [];
  for (const text of cands) {
    let s = o.alpha * lm.textLogProb(text) + o.beta * text.split(' ').length + o.gamma * text.length;
    for (const i of use) s += weights[i] * ctcTextLogProb(readings[i].lpData, readings[i].T, readings[i].C, text, lm);
    scored.push({ text, score: s });
    if (s > bestScore) {
      bestScore = s;
      best = text;
    }
  }
  scored.sort((a, b) => (b.score - a.score) || (a.text < b.text ? -1 : a.text > b.text ? 1 : 0));
  return { text: best, score: bestScore, nbest: scored.slice(0, 24) };
}

function combineNBest(readings, nbests, weights, lm, o) {
  return combineNBestWithScore(readings, nbests, weights, lm, o).text;
}

/**
 * lines[i][k] = reading {lpData, T, C} of line i with lever k (null if it failed).
 * Returns {texts, weights, lineScores, lineNbests, gamma}.
 */
function readPassage(lines, lm, over = {}) {
  const o = { ...lm.opts, ...over };
  const nb = lines.map((ln) => ln.map((r) => (r ? beamNBest(r.lpData, r.T, r.C, lm, over) : null)));
  const K = Math.max(0, ...lines.map((ln) => ln.length));
  const lineMaxLen = nb.map((ln) => {
    let m = 0;
    for (let k = 0; k < ln.length; k++) if (ln[k] && ln[k][0].text.length > m) m = ln[k][0].text.length;
    return m;
  });
  const quality = [];
  for (let k = 0; k < K; k++) {
    let score = 0;
    let chars = 0;
    for (let i = 0; i < nb.length; i++) {
      const ln = nb[i];
      if (!ln[k] || ln[k][0].text.length === 0) continue;
      score += ln[k][0].score;
      chars += Math.max(ln[k][0].text.length, 0.6 * lineMaxLen[i]);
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
    const nUse = lw.reduce((acc, x) => acc + (x > 0 ? 1 : 0), 0);
    const tLn = nUse > 1 ? ln.map((r) => (r ? tempered(r, o.temperature) : null)) : ln;
    return combineNBestWithScore(tLn, nb[i], z ? lw.map((x) => x / z) : lw, lm, o);
  });
  const texts = combined.map((c) => c.text);
  const lineScores = combined.map((c) => (Number.isFinite(c.score) ? c.score / Math.max(1, c.text.length) : null));
  const lineNbests = combined.map((c) => c.nbest || []);
  const total = sum(w);
  const weights = total > 0 ? w.map((x) => x / total) : w.map(() => 1 / Math.max(1, K));
  return { texts, weights, lineScores, lineNbests, gamma: o.gamma };
}

/** Fast character Levenshtein edit distance for WCN word alignment. */
function charEditDist(a, b) {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  let prev = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ai = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ai === b.charCodeAt(j - 1) ? 0 : 1;
      const d = prev[j] + 1;
      const ins = curr[j - 1] + 1;
      const sub = prev[j - 1] + cost;
      curr[j] = d < ins ? (d < sub ? d : sub) : (ins < sub ? ins : sub);
    }
    const tmp = prev; prev = curr; curr = tmp;
  }
  return prev[n];
}

/**
 * CTC Viterbi forced alignment of `text` against normalized log-probs `x` (T x C).
 * Returns `{ fStart: Int32Array(L), fEnd: Int32Array(L) }` per character in `text` (O(T * 2L), < 0.1 ms).
 */
function ctcViterbiAlign(x, T, C, text, sym) {
  const L = text.length;
  const fStart = new Int32Array(L);
  const fEnd = new Int32Array(L);
  if (L === 0 || T === 0) return { fStart, fEnd };

  const chars = new Int32Array(L);
  let validL = 0;
  const mapIdx = new Int32Array(L).fill(-1);
  for (let i = 0; i < L; i++) {
    const id = sym[text[i]];
    if (id !== undefined && id > 0 && id < C) {
      mapIdx[i] = validL;
      chars[validL++] = id;
    }
  }
  const fallbackSpan = () => {
    for (let i = 0; i < L; i++) {
      const s = Math.min(T - 1, Math.floor((i * T) / L));
      const e = Math.min(T - 1, Math.max(s, Math.floor(((i + 1) * T) / L) - 1));
      fStart[i] = s;
      fEnd[i] = e;
    }
    return { fStart, fEnd };
  };
  if (validL === 0) return fallbackSpan();

  const S = 2 * validL + 1;
  const lab = new Int32Array(S);
  for (let i = 0; i < validL; i++) lab[2 * i + 1] = chars[i];

  let prev = new Float64Array(S).fill(-Infinity);
  let curr = new Float64Array(S).fill(-Infinity);
  const bp = new Uint8Array(T * S);
  prev[0] = x[0];
  if (S > 1) prev[1] = x[lab[1]];

  for (let t = 1; t < T; t++) {
    const off = t * C;
    const bpOff = t * S;
    curr.fill(-Infinity);
    for (let s = 0; s < S; s++) {
      let best = prev[s];
      let step = 0;
      if (s > 0 && prev[s - 1] > best) {
        best = prev[s - 1];
        step = 1;
      }
      if (s > 1 && (s & 1) === 1 && lab[s] !== lab[s - 2] && prev[s - 2] > best) {
        best = prev[s - 2];
        step = 2;
      }
      if (best > -Infinity) {
        curr[s] = best + x[off + lab[s]];
        bp[bpOff + s] = step;
      }
    }
    const tmp = prev; prev = curr; curr = tmp;
  }

  let s = S > 1 && prev[S - 2] > prev[S - 1] ? S - 2 : S - 1;
  if (prev[s] === -Infinity) return fallbackSpan();

  const vStart = new Int32Array(validL).fill(T);
  const vEnd = new Int32Array(validL).fill(-1);
  for (let t = T - 1; t >= 0; t--) {
    if ((s & 1) === 1) {
      const ci = (s - 1) >> 1;
      if (t < vStart[ci]) vStart[ci] = t;
      if (t > vEnd[ci]) vEnd[ci] = t;
    }
    if (t > 0) s -= bp[t * S + s];
  }
  for (let i = 0; i < L; i++) {
    const vi = mapIdx[i];
    if (vi >= 0 && vEnd[vi] >= vStart[vi]) {
      fStart[i] = vStart[vi];
      fEnd[i] = vEnd[vi];
    } else {
      const fb = Math.min(T - 1, Math.floor((i * T) / L));
      fStart[i] = fb;
      fEnd[i] = fb;
    }
  }
  return { fStart, fEnd };
}

/**
 * Word-level Tsallis entropy (alpha = 1/3) confidence + Word Confusion Network (WCN) top-5 alternatives
 * with fast local beam fallback (width = 16) for flagged low-diversity words.
 *
 * Returns `[{ text, conf, wcnProb, flagged, alts: [{ text, prob }] }]` with uppercase `text`
 * matching `lineResults[i].text`.
 */
function analyzeLineUncertainty(reading, bestText, nbest, lm, o = {}) {
  const normText = String(bestText || '').trim().toLowerCase().replace(/\s+/g, ' ');
  if (!normText || !reading || reading.T <= 0) return [];
  const refWords = normText.split(' ').filter(Boolean);
  const N = refWords.length;
  if (N === 0) return [];

  const temp = Number.isFinite(o.temperature) ? o.temperature : 1.0;
  const { lpData: x, T, C } = tempered(reading, temp);

  // 1. Per-frame blank-marginalized Tsallis (alpha = 2) concentration / inverse Hill diversity:
  //    q_nb = max(1e-9, 1 - exp(x[t,0])),  c_t = 1 - H_2(p_tilde) = sum_{c=1..C-1} (exp(x[t,c]) / q_nb)^2 in [1/38, 1]
  //    Tail-noise immune and exact: 1.00 = single sharp letter, 0.50 = 2-way tie, 0.33 = 3-way tie, 0.25 = 4-way tie.
  const frameInvHill = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    const off = t * C;
    const pBlank = Math.exp(x[off]);
    const qNb = Math.max(1e-9, 1 - pBlank);
    const invQ = 1.0 / qNb;
    let sumSq = 0;
    for (let c = 1; c < C; c++) {
      const pt = Math.exp(x[off + c]) * invQ;
      sumSq += pt * pt;
    }
    frameInvHill[t] = Number.isFinite(sumSq) ? Math.max(0, Math.min(1, sumSq)) : 0;
  }

  // 2. CTC Viterbi forced alignment -> per-word worst-letter target-aware acoustic confidence
  //    charConf(t) = sqrt(p_target(t) * invHill_{1/3}(t)) catches 2-way ties, blank-forced deletions & LM overrides!
  let sym = lm?.sym;
  if (!sym) {
    sym = {};
    if (vocab) for (let i = 1; i < vocab.length; i++) sym[vocab[i]] = i;
  }
  const { fStart, fEnd } = ctcViterbiAlign(x, T, C, normText, sym);
  const wordConfs = new Float64Array(N);
  const wordStart = new Int32Array(N);
  const wordEnd = new Int32Array(N);
  let pos = 0;
  for (let wi = 0; wi < N; wi++) {
    const w = refWords[wi];
    const c0 = pos;
    const c1 = pos + w.length;
    let wConf = 1.0;
    let ws = T - 1;
    let we = 0;
    for (let ci = c0; ci < c1; ci++) {
      const fs = fStart[ci];
      const fe = fEnd[ci];
      const cid = sym[normText[ci]];
      if (fs < ws) ws = fs;
      if (fe > we) we = fe;
      let charPeak = 0;
      for (let t = fs; t <= fe; t++) {
        const pTarget = cid !== undefined ? Math.exp(x[t * C + cid]) : 0;
        const cConf = Math.sqrt(Math.max(0, pTarget * frameInvHill[t]));
        if (cConf > charPeak) charPeak = cConf;
      }
      if (charPeak < wConf) wConf = charPeak;
    }
    wordConfs[wi] = Number.isFinite(wConf) ? Math.max(0, Math.min(1, wConf)) : 0;
    wordStart[wi] = Math.min(ws, we);
    wordEnd[wi] = Math.max(ws, we);
    pos = c1 + 1; // skip separating space
  }

  // 3. Word Confusion Network (WCN) over top M = 24 deduplicated N-best hypotheses
  const hyps = [];
  const seenH = new Set();
  if (Array.isArray(nbest)) {
    for (const h of nbest) {
      if (!h || !Number.isFinite(h.score)) continue;
      const t = String(h.text || '').trim().toLowerCase().replace(/\s+/g, ' ');
      if (!t || seenH.has(t)) continue;
      seenH.add(t);
      hyps.push({ text: t, score: h.score });
      if (hyps.length >= 24) break;
    }
  }
  if (!seenH.has(normText)) {
    const topS = hyps.length ? hyps[0].score : 0;
    hyps.unshift({ text: normText, score: topS });
  }

  const slotMass = Array.from({ length: N }, () => new Map());
  const s0 = hyps[0].score;
  const hProbs = new Float64Array(hyps.length);
  let pSum = 0;
  for (let m = 0; m < hyps.length; m++) {
    const p = Math.exp(Math.max(-60, (hyps[m].score - s0) / 1.5));
    hProbs[m] = p;
    pSum += p;
  }
  const invPSum = pSum > 0 ? 1.0 / pSum : 1.0;

  // Align each hypothesis's words to `refWords` with char-edit-weighted Levenshtein DP
  for (let m = 0; m < hyps.length; m++) {
    const pm = hProbs[m] * invPSum;
    const hWords = hyps[m].text.split(' ').filter(Boolean);
    const K = hWords.length;
    if (K === 0) continue;
    if (hyps[m].text === normText) {
      for (let i = 0; i < N; i++) {
        slotMass[i].set(refWords[i], (slotMass[i].get(refWords[i]) || 0) + pm);
      }
      continue;
    }
    const stride = K + 1;
    const dp = new Float64Array((N + 1) * stride);
    const op = new Uint8Array((N + 1) * stride); // 1=diag(sub/match), 2=up(del ref), 3=left(ins hyp)
    for (let i = 1; i <= N; i++) { dp[i * stride] = i * 1.05; op[i * stride] = 2; }
    for (let j = 1; j <= K; j++) { dp[j] = j * 1.05; op[j] = 3; }
    for (let i = 1; i <= N; i++) {
      const rw = refWords[i - 1];
      for (let j = 1; j <= K; j++) {
        const hw = hWords[j - 1];
        const subCost = rw === hw ? 0 : charEditDist(rw, hw) / Math.max(rw.length, hw.length, 1);
        const cDiag = dp[(i - 1) * stride + (j - 1)] + subCost;
        const cUp = dp[(i - 1) * stride + j] + 1.05;
        const cLeft = dp[i * stride + (j - 1)] + 1.05;
        if (cDiag <= cUp && cDiag <= cLeft) {
          dp[i * stride + j] = cDiag;
          op[i * stride + j] = 1;
        } else if (cUp <= cLeft) {
          dp[i * stride + j] = cUp;
          op[i * stride + j] = 2;
        } else {
          dp[i * stride + j] = cLeft;
          op[i * stride + j] = 3;
        }
      }
    }
    let i = N;
    let j = K;
    while (i > 0 || j > 0) {
      const code = op[i * stride + j];
      if (code === 1) {
        const hw = hWords[j - 1];
        slotMass[i - 1].set(hw, (slotMass[i - 1].get(hw) || 0) + pm);
        i--;
        j--;
      } else if (code === 2) {
        i--;
      } else {
        j--;
      }
    }
  }

  // 4. Flag low-confidence words & run fast local fallback beam (width = 16) when < 5 alternatives
  const out = [];
  for (let wi = 0; wi < N; wi++) {
    const rw = refWords[wi];
    const conf = wordConfs[wi];
    const wcnProb = Math.max(0, Math.min(1, slotMass[wi].get(rw) || 0));
    const flagged = conf < 0.58 || wcnProb < 0.70;
    const candMap = new Map(slotMass[wi]);
    if (!candMap.has(rw)) candMap.set(rw, Math.max(wcnProb, 1e-6));

    if (flagged && lm && candMap.size < 5) {
      const f0 = Math.max(0, wordStart[wi] - 2);
      const f1 = Math.min(T, wordEnd[wi] + 3);
      const locT = f1 - f0;
      if (locT >= 2) {
        const sliceLp = reading.lpData.subarray(f0 * C, f1 * C);
        const prevWid = wi === 0 ? BOS_WID : lm.wordId(refWords[wi - 1]);
        const locNb = beamNBest(sliceLp, locT, C, lm, {
          ...o,
          width: 16,
          initPrevWid: prevWid,
          eosWeight: wi === N - 1 ? (o.eosWeight ?? 0) : 0,
        });
        if (locNb.length > 0 && Number.isFinite(locNb[0].score)) {
          const ls0 = locNb[0].score;
          const locP = locNb.map((c) => (Number.isFinite(c.score) ? Math.exp(Math.max(-60, (c.score - ls0) / 1.5)) : 0));
          const locSum = locP.reduce((a, b) => a + b, 0) || 1;
          const tailScale = Math.max(0.05, 1 - wcnProb) * 0.5;
          for (let k = 0; k < locNb.length && candMap.size < 5; k++) {
            const cand = locNb[k].text.trim().toLowerCase();
            if (!cand || cand.includes(' ') || candMap.has(cand)) continue;
            candMap.set(cand, (locP[k] / locSum) * tailScale);
          }
          // If still < 5, allow short multi-word split hypotheses from the local beam
          for (let k = 0; k < locNb.length && candMap.size < 5; k++) {
            const cand = locNb[k].text.trim().toLowerCase();
            if (!cand || candMap.has(cand)) continue;
            candMap.set(cand, (locP[k] / locSum) * tailScale * 0.8);
          }
        }
      }
    }

    // Place 1-best first, followed by top 4 distinct alternatives descending by mass, then sum-normalize
    const bestMass = Math.max(candMap.get(rw) || 0, 1e-6);
    const others = [];
    for (const [text, mass] of candMap.entries()) {
      if (text !== rw && Number.isFinite(mass) && mass > 0) others.push({ text, mass });
    }
    others.sort((a, b) => (b.mass - a.mass) || (a.text < b.text ? -1 : a.text > b.text ? 1 : 0));
    const top = [{ text: rw, mass: bestMass }, ...others.slice(0, 4)];
    const normZ = top.reduce((a, b) => a + b.mass, 0) || 1;
    const alts = top.map((item) => ({
      text: item.text.toUpperCase(),
      prob: Number((item.mass / normZ).toFixed(4)),
    }));
    // Adjust first entry slightly if rounding drifted sum away from 1.0
    if (alts.length > 0) {
      const restSum = alts.slice(1).reduce((a, b) => a + b.prob, 0);
      alts[0].prob = Number(Math.max(0, 1 - restSum).toFixed(4));
    }

    out.push({
      text: rw.toUpperCase(),
      conf: Number(conf.toFixed(4)),
      wcnProb: Number(wcnProb.toFixed(4)),
      flagged,
      alts,
    });
  }
  return out;
}

// How the two models are read together (chosen on simulated dev lines). "both" in models/pentop-v4-stereo-meta.json overrides it; false turns it off.
const BOTH_DEFAULTS = {
  alpha: 0.55, beta: 0, gamma: 1.5, temperature: 1.05, wordShare: 0.82, floor: 0.65, bigramWeight: 0.65, eosWeight: 0.35,
  entropyGateMin: 0.9, entropyRef: 0.75, nbest: 12, sharpness: 2, minScorePerChar: -0.35,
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
function combineReadings(list, lm, over = {}, perReadingOpts = null) {
  const o = { ...BOTH_DEFAULTS, ...over };
  const nbests = list.map((r, i) => {
    const ro = perReadingOpts?.[i] ? { ...o, ...perReadingOpts[i] } : o;
    return beamNBest(r.lpData, r.T, r.C, lm, ro);
  });
  const maxLen = Math.max(0, ...nbests.map((nb) => nb[0]?.text?.length || 0));
  const quality = nbests.map((nb) => {
    const len = nb[0]?.text?.length || 0;
    return len > 0 ? nb[0].score / Math.max(len, 0.6 * maxLen) : -Infinity;
  });
  const top = quality.length ? Math.max(...quality) : -Infinity;
  let weights = quality.map((q) => (q > -Infinity ? Math.exp(o.sharpness * (q - top)) : 0));
  const total = weights.reduce((a, b) => a + b, 0);
  const tw = o.totalWeight ?? 1;
  weights = total > 0 ? weights.map((w) => (w / total) * tw) : weights.map(() => tw / Math.max(1, weights.length));
  const nUse = weights.reduce((acc, w) => acc + (w > 0 ? 1 : 0), 0);
  const tList = nUse > 1 ? list.map((r) => tempered(r, o.temperature)) : list;
  const best = combineNBestWithScore(tList, nbests, weights, lm, o);
  return { ...best, weights };
}

function ensureLexiconLoaded() {
  if (languageModel) return Promise.resolve();
  if (!lexLoadingPromise) {
    lexLoadingPromise = (async () => {
      try {
        const [lexRes, lmRes, wordlmRes] = await Promise.all([
          fetch(LEXICON_URL).catch(() => null),
          fetch(CHAR_LM_URL).catch(() => null),
          fetch(WORD_LM_URL).catch(() => null),
        ]);
        if (lexRes?.ok && lmRes?.ok) {
          const [lexJson, lmJson, wordlmBuf] = await Promise.all([
            lexRes.json(),
            lmRes.json(),
            wordlmRes?.ok && typeof wordlmRes.arrayBuffer === 'function' ? wordlmRes.arrayBuffer().catch(() => null) : null,
          ]);
          languageModel = new LineLanguageModel(lexJson, lmJson, wordlmBuf);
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

let partnerIdleTimer = null;

async function releasePartner() {
  if (partnerIdleTimer) {
    clearTimeout(partnerIdleTimer);
    partnerIdleTimer = null;
  }
  const p = partnerLoading;
  partnerLoading = null;
  if (!p) return;
  const helper = await p.catch(() => null);
  if (helper?.session) await releaseSession(helper.session);
}

function touchPartnerIdleRelease() {
  if (partnerIdleTimer) clearTimeout(partnerIdleTimer);
  partnerIdleTimer = setTimeout(() => {
    partnerIdleTimer = null;
    releasePartner();
  }, 180000);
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
          bigramSize: languageModel?.bigramSize || 0,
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
    bigramSize: languageModel?.bigramSize || 0,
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
  // Bucket dynamic sequence lengths to multiples of 64 (<= 10 shapes) so ORT WASM BFCArena stays bounded on 8 GB M1!
  let tensorSteps = featObj.tensorSteps;
  let tensorData = featObj.data;
  if (padSteps === 0 && (isStereoFeat || inFeatures >= 19)) {
    const bucket = Math.min(maxSteps, Math.max(64, Math.ceil(featObj.validSteps / 64) * 64));
    if (bucket > tensorSteps) {
      const padded = new Float32Array(bucket * featObj.inFeatures);
      padded.set(featObj.data);
      tensorData = padded;
      tensorSteps = bucket;
    }
  }
  const inputTensor = new ort.Tensor('float32', tensorData, [1, tensorSteps, featObj.inFeatures]);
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
  let partnerDecoderOver = null;
  const both = { ...BOTH_DEFAULTS, ...(meta?.both || {}) };
  if (isStereo && useLexicon && languageModel && meta?.both !== false && lineCandidates.some((job) => job.cam1)) {
    const helper = await loadPartner();
    if (helper) touchPartnerIdleRelease();
    partnerVersion = helper?.meta.version;
    partnerDecoderOver = helper?.meta?.decoder || null;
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
  let lineNbests = null;
  const decoderOver = meta?.decoder || {};
  if (useLexicon && languageModel) {
    // With one lever, lines that both models read are decided below; with several, the levers are judged on the whole passage first
    const alone = readings.map((_, i) => i).filter((i) => readings[i].some(Boolean) && (levers.length > 1 || !second[i]));
    texts = [];
    lineScores = [];
    lineNbests = [];
    if (alone.length) {
      const r = readPassage(alone.map((i) => readings[i]), languageModel, decoderOver);
      weights = r.weights;
      alone.forEach((i, k) => {
        texts[i] = r.texts[k];
        lineScores[i] = r.lineScores[k];
        lineNbests[i] = r.lineNbests[k];
      });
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
      readings[i][bestLever] = second[i]; // the two-camera reading failed: camera 1 alone (uses mono decoder w/ wordlm!)
      const monoOver = partnerDecoderOver || both;
      const nbList = beamNBest(second[i].lpData, second[i].T, second[i].C, languageModel, monoOver);
      const nb = nbList[0];
      texts[i] = nb.text; lineScores[i] = nb.text ? nb.score / nb.text.length : null; lineNbests[i] = nbList.slice(0, 24); shares[i] = [0, 1];
      continue;
    }
    const r = combineReadings([main, second[i]], languageModel, both, [decoderOver, partnerDecoderOver || decoderOver]);
    if (!r.text) continue;
    texts[i] = r.text; lineScores[i] = r.score / r.text.length; lineNbests[i] = r.nbest || []; shares[i] = r.weights;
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
    const winLower = (texts && texts[i]) || greedy.text;
    const textOut = winLower.toUpperCase();
    const rawOut = greedy.text.toUpperCase();
    const bScore = lineScores && Number.isFinite(lineScores[i]) ? Number(lineScores[i].toFixed(3)) : null;

    if (textOut) {
      const effLm = useLexicon && languageModel ? languageModel : null;
      const effOpts = shares[i] ? both : { ...(effLm ? effLm.opts : DECODER_DEFAULTS), ...decoderOver };
      const lineWords = analyzeLineUncertainty(out, winLower, lineNbests ? lineNbests[i] : [], effLm, effOpts);
      lineResults.push({
        lineNumber: lineCandidates[i].lineNumber,
        text: textOut,
        rawText: rawOut,
        confidence: greedy.confidence,
        beamScorePerChar: bScore,
        words: lineWords,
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
    bigramSize: languageModel?.bigramSize || 0,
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
