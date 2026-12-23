/**
 * PenTop Dedicated Inference Web Worker (ES Module — Optimized v3)
 *
 * Runs ALL heavy neural work completely OFF the UI main thread (0 ms UI jank):
 *  - ONNX Runtime Web WASM SIMD (auto 2-4 threads when COOP/COEP isolated!)
 *  - Strict Pad-to-288 alignment (matches batched training SE/BN stats!)
 *  - Strict `tensor.dispose()` on every input & output tensor (zero VRAM/WASM leaks)
 *  - Lazy sequential lexicon + bigram + Prefix-Trie loading (saves peak RAM)
 *  - Blank-Pruned Prefix Beam Search with Prefix-Trie Lookahead, Temperature Scaling (T=1.15),
 *    beamWidth=24, double-space guard, and Bigram-Gated Compound Space Splitter
 *  - Passage-Level Blind Auto-Lever Search (includes L=0 raw pen-top + early-exit!)
 */

const ORT_MODULE_URL = '/vendor/ort/ort.wasm.min.mjs';
const META_URL = '/models/pentop-ctc-meta.json';
const LEXICON_URL = '/models/lexicon-50k.json';
const BIGRAMS_URL = '/models/bigrams.json';

let ort = null;
let session = null;
let meta = null;
let vocab = null;
let lexiconMap = null;
let prefixMaxLp = null;
let bigramMap = null;
let lexLoaded = false;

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

function wordBonus(word, prevWord = '', bigramWeight = 0.65) {
  if (!lexiconMap || !word) return 0;
  const w = word.includes("'") ? word.replace(/'/g, '') : word;
  if (!w) return 0;
  const lp = lexiconMap.get(w);
  let score = lp !== undefined ? Math.max(0.25, 2.2 + 0.14 * lp) : -0.55;
  if (prevWord && bigramMap) {
    const pw = prevWord.includes("'") ? prevWord.replace(/'/g, '') : prevWord;
    const bg = bigramMap.get(`${pw} ${w}`);
    if (bg !== undefined) score += bigramWeight * bg;
  }
  return score;
}

function prefixLookaheadBonus(partialWord) {
  if (!prefixMaxLp || !partialWord) return 0;
  const w = partialWord.includes("'") ? partialWord.replace(/'/g, '') : partialWord;
  if (!w) return 0;
  const mlp = prefixMaxLp.get(w);
  return mlp !== undefined ? Math.max(0.25, 2.2 + 0.14 * mlp) : -0.55;
}

function splitMergedWords(text) {
  if (!text || !lexiconMap || !bigramMap) return text;
  const out = [];
  for (const tok of text.split(' ')) {
    if (!tok) continue;
    const curLp = lexiconMap.get(tok);
    if (tok.length < 5 || (curLp !== undefined && curLp > -12.0) || tok.includes("'")) {
      out.push(tok);
      continue;
    }
    let bestSplit = null;
    let bestScore = -1e9;
    for (let k = 1; k < tok.length; k++) {
      const a = tok.slice(0, k);
      const b = tok.slice(k);
      if ((a.length === 1 && a !== 'a' && a !== 'i') || (b.length === 1 && b !== 'a' && b !== 'i')) continue;
      const lpa = lexiconMap.get(a);
      const lpb = lexiconMap.get(b);
      if (lpa === undefined || lpb === undefined) continue;
      const bg = bigramMap.get(`${a} ${b}`) || 0;
      if (bg < 0.70 || lpa < -9.5 || lpb < -9.5) continue;
      const sc = lpa + lpb + 5.0 * bg;
      if (sc > bestScore) {
        bestScore = sc;
        bestSplit = [a, b];
      }
    }
    if (bestSplit) out.push(bestSplit[0], bestSplit[1]);
    else out.push(tok);
  }
  return out.join(' ');
}

function lastTwoWords(pref) {
  let end = pref.length;
  while (end > 0 && pref.charCodeAt(end - 1) === 32) end--;
  if (end === 0) return ['', ''];
  const sp1 = pref.lastIndexOf(' ', end - 1);
  if (sp1 < 0) return ['', pref.slice(0, end)];
  const lastW = pref.slice(sp1 + 1, end);
  const sp2 = pref.lastIndexOf(' ', sp1 - 1);
  const prevW = sp2 >= 0 ? pref.slice(sp2 + 1, sp1) : pref.slice(0, sp1);
  return [prevW, lastW];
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

function prefixBeamSearch(
  logProbs,
  T,
  C,
  useLexicon,
  beamWidth = 24,
  lmWeight = 1.35,
  bigramWeight = 0.65,
  lookaheadWeight = 0.85,
  temperature = 1.15,
  topK = 6,
  blankSkipThresh = -0.02
) {
  // Apply temperature scaling cleanly into a compact scratch buffer
  const lpWork = new Float32Array(T * C);
  const invTemp = 1 / temperature;
  for (let t = 0; t < T; t++) {
    const off = t * C;
    let maxV = -Infinity;
    for (let c = 0; c < C; c++) {
      const v = logProbs[off + c] * invTemp;
      lpWork[off + c] = v;
      if (v > maxV) maxV = v;
    }
    let sumExp = 0;
    for (let c = 0; c < C; c++) sumExp += Math.exp(lpWork[off + c] - maxV);
    const lse = maxV + Math.log(sumExp);
    for (let c = 0; c < C; c++) lpWork[off + c] -= lse;
  }

  // Blank-frame pruning (preserving 1 blank separator between non-blank clusters!)
  const keptSteps = [];
  let prevKept = -2;
  for (let t = 0; t < T; t++) {
    if (lpWork[t * C] < blankSkipThresh) {
      if (keptSteps.length > 0 && t > prevKept + 1) keptSteps.push(t - 1);
      keptSteps.push(t);
      prevKept = t;
    }
  }
  if (keptSteps.length === 0) return '';

  let beams = new Map();
  beams.set('', { pb: 0, pnb: -Infinity, cLm: 0, laLm: 0, tot: 0 });
  const topIds = new Int32Array(topK);
  const topVals = new Float32Array(topK);

  for (let sIdx = 0; sIdx < keptSteps.length; sIdx++) {
    const t = keptSteps[sIdx];
    const off = t * C;
    const pBlankStep = lpWork[off];

    for (let k = 0; k < topK; k++) {
      topIds[k] = -1;
      topVals[k] = -Infinity;
    }
    for (let c = 1; c < C; c++) {
      const v = lpWork[off + c];
      if (v > topVals[topK - 1]) {
        let pos = topK - 1;
        while (pos > 0 && v > topVals[pos - 1]) {
          topVals[pos] = topVals[pos - 1];
          topIds[pos] = topIds[pos - 1];
          pos--;
        }
        topVals[pos] = v;
        topIds[pos] = c;
      }
    }

    const nextBeams = new Map();
    const upd = (pref, pb, pnb, cLm, laLm) => {
      const cur = nextBeams.get(pref);
      if (!cur) {
        nextBeams.set(pref, { pb, pnb, cLm, laLm, tot: 0 });
      } else {
        cur.pb = logSumExp2(cur.pb, pb);
        cur.pnb = logSumExp2(cur.pnb, pnb);
        cur.cLm = cLm;
        cur.laLm = laLm;
      }
    };

    for (const [pref, st] of beams.entries()) {
      const pTot = logSumExp2(st.pb, st.pnb);
      upd(pref, pTot + pBlankStep, -Infinity, st.cLm, st.laLm);

      const lastCh = pref.length > 0 ? pref[pref.length - 1] : '';
      for (let k = 0; k < topK; k++) {
        const idx = topIds[k];
        const lp = topVals[k];
        if (idx <= 0 || lp < -9.0) continue;
        const ch = vocab[idx];
        if (ch === lastCh) {
          upd(pref, -Infinity, st.pnb + lp, st.cLm, st.laLm);
          // Double-space guard: never emit '  ' after a blank!
          if (st.pb > -Infinity && ch !== ' ') {
            const newPref = pref + ch;
            let newLa = st.laLm;
            if (useLexicon && prefixMaxLp && lookaheadWeight > 0) {
              const sp = newPref.lastIndexOf(' ');
              const curW = sp >= 0 ? newPref.slice(sp + 1) : newPref;
              newLa = lookaheadWeight * lmWeight * prefixLookaheadBonus(curW);
            }
            upd(newPref, -Infinity, st.pb + lp, st.cLm, newLa);
          }
        } else {
          if (ch === ' ' && (!pref || lastCh === ' ')) continue;
          const newPref = pref + ch;
          if (ch === ' ') {
            let newCLm = st.cLm;
            if (useLexicon && lexiconMap) {
              const [prevW, lastW] = lastTwoWords(pref);
              newCLm = st.cLm + lmWeight * wordBonus(lastW, prevW, bigramWeight);
            }
            upd(newPref, -Infinity, pTot + lp, newCLm, 0);
          } else {
            let newLa = 0;
            if (useLexicon && prefixMaxLp && lookaheadWeight > 0) {
              const sp = newPref.lastIndexOf(' ');
              const curW = sp >= 0 ? newPref.slice(sp + 1) : newPref;
              newLa = lookaheadWeight * lmWeight * prefixLookaheadBonus(curW);
            }
            upd(newPref, -Infinity, pTot + lp, st.cLm, newLa);
          }
        }
      }
    }

    const arr = [];
    for (const entry of nextBeams.entries()) {
      const st = entry[1];
      st.tot = logSumExp2(st.pb, st.pnb) + st.cLm + st.laLm;
      arr.push(entry);
    }
    arr.sort((a, b) => b[1].tot - a[1].tot);
    beams = new Map(arr.slice(0, beamWidth));
  }

  let bestPref = '';
  let bestScore = -Infinity;
  for (const [pref, st] of beams.entries()) {
    const clean = pref.trim();
    let finalLm = st.cLm;
    if (useLexicon && lexiconMap && clean && !pref.endsWith(' ')) {
      const [prevW, lastW] = lastTwoWords(clean);
      finalLm += lmWeight * wordBonus(lastW, prevW, bigramWeight);
    }
    const sc = logSumExp2(st.pb, st.pnb) + finalLm;
    if (sc > bestScore) {
      bestScore = sc;
      bestPref = clean;
    }
  }
  return useLexicon ? splitMergedWords(bestPref) : bestPref;
}

async function ensureLexiconLoaded() {
  if (lexLoaded) return;
  lexLoaded = true;
  const [lexRes, bgRes] = await Promise.all([
    fetch(LEXICON_URL).catch(() => null),
    fetch(BIGRAMS_URL).catch(() => null),
  ]);
  if (lexRes && lexRes.ok) {
    const lexData = await lexRes.json();
    const map = new Map();
    const prefMap = new Map();
    const words = lexData.words || [];
    const logp100 = lexData.logp100 || [];
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      const lp = (logp100[i] || -1400) / 100;
      map.set(w, lp);
      for (let k = 1; k <= w.length; k++) {
        const pref = w.slice(0, k);
        const prev = prefMap.get(pref);
        if (prev === undefined || lp > prev) prefMap.set(pref, lp);
      }
    }
    lexiconMap = map;
    prefixMaxLp = prefMap;
  }
  if (bgRes && bgRes.ok) {
    const bgData = await bgRes.json();
    const bmap = new Map();
    for (const [k, v] of Object.entries(bgData.bigrams || {})) bmap.set(k, v / 100);
    bigramMap = bmap;
  }
}

async function initEngine({ loadLexicon = false } = {}) {
  if (!session || !meta) {
    const metaRes = await fetch(META_URL);
    if (!metaRes.ok) throw new Error(`Model metadata not found (${metaRes.status})`);
    meta = await metaRes.json();
    vocab = meta.vocab;

    const ortMod = await import(ORT_MODULE_URL);
    ort = ortMod.default || ortMod;
    ort.env.wasm.wasmPaths = '/vendor/ort/';
    // Enable 2-4 WASM threads automatically when COOP/COEP cross-origin isolation is active!
    const hc = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 2 : 1;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, Math.max(2, Math.floor(hc / 2))) : 1;

    const modelUrl = `/${meta.modelFile.replace(/^\/+/, '')}`;
    session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
  }

  if (loadLexicon) await ensureLexiconLoaded();

  return {
    ok: true,
    meta,
    threads: ort?.env?.wasm?.numThreads || 1,
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
    lexiconSize: lexiconMap?.size || 0,
    bigramSize: bigramMap?.size || 0,
  };
}

async function runSingleCandidate(packed, stepRatio, maxSteps, inFeatures, padSteps) {
  const featObj = extractFromPacked(packed, stepRatio, maxSteps, inFeatures, padSteps);
  if (!featObj) return null;
  const inputTensor = new ort.Tensor('float32', featObj.data, [1, featObj.tensorSteps, featObj.inFeatures]);
  let outputs = null;
  try {
    outputs = await session.run({ features: inputTensor }, ['log_probs']);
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

async function decodeLines({ lineCandidates, useLexicon }) {
  if (!session) await initEngine({ loadLexicon: useLexicon });
  else if (useLexicon && !lexLoaded) await ensureLexiconLoaded();

  const t0 = performance.now();
  const stepRatio = meta?.stepRatio ?? 0.19;
  const maxSteps = meta?.maxSteps ?? 288;
  const padSteps = meta?.padSteps ?? 288;
  const inFeatures = meta?.inFeatures ?? 11;

  // Passage-level auto-lever: find longest line to lock winning lever ONCE, then 1 pass/line!
  let anchorIdx = 0;
  let maxLen = -1;
  for (let i = 0; i < lineCandidates.length; i++) {
    const len = lineCandidates[i].candidates[0]?.packed?.length || 0;
    if (len > maxLen) {
      maxLen = len;
      anchorIdx = i;
    }
  }

  let lockedLeverPx = null;
  let anchorCached = null;

  const anchorJob = lineCandidates[anchorIdx];
  if (anchorJob && anchorJob.candidates.length > 1) {
    let bestSc = -Infinity;
    for (let ci = 0; ci < anchorJob.candidates.length; ci++) {
      const cand = anchorJob.candidates[ci];
      const out = await runSingleCandidate(cand.packed, stepRatio, maxSteps, inFeatures, padSteps);
      if (!out) continue;
      const sc = ctcConfidenceScore(out.lpData, out.T, out.C);
      if (sc > bestSc) {
        bestSc = sc;
        lockedLeverPx = cand.leverPx;
        anchorCached = out;
      }
      // Early-exit when first (saved/default) lever already achieves sharp, high-confidence peaks!
      if (ci === 0 && sc >= 0.78) break;
    }
  }

  const lineResults = [];
  let confSum = 0;
  let confLines = 0;

  for (let i = 0; i < lineCandidates.length; i++) {
    const lineJob = lineCandidates[i];
    let out = null;
    if (i === anchorIdx && anchorCached) {
      out = anchorCached;
    } else {
      const chosenCand =
        lockedLeverPx !== null
          ? lineJob.candidates.find((c) => c.leverPx === lockedLeverPx) || lineJob.candidates[0]
          : lineJob.candidates[0];
      if (!chosenCand) continue;
      out = await runSingleCandidate(chosenCand.packed, stepRatio, maxSteps, inFeatures, padSteps);
    }
    if (!out) continue;

    const greedy = greedyDecode(out.lpData, out.T, out.C);
    const beamText = useLexicon
      ? prefixBeamSearch(out.lpData, out.T, out.C, true, 24, 1.35, 0.65, 0.85, 1.15, 6, -0.02)
      : greedy.text;

    const textOut = (beamText || greedy.text).toUpperCase();
    const rawOut = greedy.text.toUpperCase();

    if (textOut) {
      lineResults.push({
        lineNumber: lineJob.lineNumber,
        text: textOut,
        rawText: rawOut,
        confidence: greedy.confidence,
      });
      confSum += greedy.confidence;
      confLines++;
    }
  }

  const elapsedMs = Math.round(performance.now() - t0);
  const fullText = lineResults.map((l) => l.text).join('\n');
  const fullRaw = lineResults.map((l) => l.rawText).join('\n');
  const words = fullText ? fullText.split(/\s+/).filter(Boolean).length : 0;

  return {
    engine: 'neural-ctc',
    workerOffloaded: true,
    threads: ort?.env?.wasm?.numThreads || 1,
    text: fullText,
    rawText: fullRaw,
    confidence: confLines > 0 ? Math.round(confSum / confLines) : 0,
    lineResults,
    wordCount: words,
    charCount: fullText.replace(/\s+/g, '').length,
    elapsedMs,
    autoLeverPx: lockedLeverPx,
  };
}

self.addEventListener('message', async (ev) => {
  const { id, type, payload } = ev.data || {};
  try {
    if (type === 'init') {
      const info = await initEngine(payload || {});
      self.postMessage({ id, ok: true, result: info });
    } else if (type === 'decode') {
      const res = await decodeLines(payload);
      self.postMessage({ id, ok: true, result: res });
    } else {
      throw new Error(`Unknown worker command: ${type}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.message || String(err) });
  }
});
