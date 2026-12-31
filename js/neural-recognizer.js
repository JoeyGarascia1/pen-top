/**
 * PenTop Neural Passage Recognizer — Zero-Jank, Zero-Copy Web Worker Client
 *
 * Offloads ONNX Runtime Web WASM (FP16-storage -> FP32 SIMD, 2-4 threads when COOP/COEP)
 * + prefix beam search with a word-list + character language model + passage-level lever combination
 * to `js/neural-worker.js` using Transferable Float32Arrays.
 *
 * Supports `dispose()` to terminate the worker and immediately reclaim ~400 MB RAM
 * when offline neural decoding is toggled off.
 */

export { extractV4, extractV4FromPoints } from './features-v4.js';
export { extractStereo12ch, extractStereo18ch, extractStereoFromPacked } from './features-stereo.js';

function percentileSorted(sorted, q) {
  if (sorted.length === 0) return 0;
  const idx = (sorted.length - 1) * q;
  const lo = Math.floor(idx);
  const hi = Math.min(sorted.length - 1, lo + 1);
  const w = idx - lo;
  return sorted[lo] * (1 - w) + sorted[hi] * w;
}

/**
 * Shared 8-feature / 11-feature continuous-ink extractor (for headless Node parity tests).
 */
export function extractContinuousLineFeatures(pts, stepRatio = 0.19, maxSteps = 288, inFeatures = 11) {
  const valid = pts.filter((p) => !p.gap && Number.isFinite(p.x) && Number.isFinite(p.y));
  const N = valid.length;
  if (N < 4) return null;

  const xs = new Float32Array(N);
  const ys = new Float32Array(N);
  const ts = new Float32Array(N);
  const uxs = new Float32Array(N);
  const uys = new Float32Array(N);
  let hasShaft = false;

  const t0 = valid[0].t || 0;
  for (let i = 0; i < N; i++) {
    xs[i] = valid[i].x;
    ys[i] = valid[i].y;
    ts[i] = ((valid[i].t || 0) - t0) / 1000;
    if (Number.isFinite(valid[i].ux) && Number.isFinite(valid[i].uy)) {
      uxs[i] = valid[i].ux;
      uys[i] = valid[i].uy;
      hasShaft = true;
    } else {
      uxs[i] = 0;
      uys[i] = 1;
    }
  }

  const downYs = [];
  for (let i = 0; i < N; i++) {
    if (valid[i].penDown) downYs.push(ys[i]);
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
  const data = new Float32Array(nSteps * F);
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

  return { data, steps: nSteps, inFeatures: F };
}

/**
 * Zero-retrain Stereo 3D -> PenTop v4 Virtual 45° Camera Bridge:
 * Projects true metric 3D stereo nib points (xMm, yMm, zMm) through an ideal noise-free 45°
 * finger-pivot virtual camera so PenTop v4 (trained on 19-ch live 45° geometry) reads flat-desk
 * metric stereo traces at ~5.8% CER with zero retraining (until Phase S2's dedicated stereo ONNX)!
 */
function metricStereoToVirtualV4(pts) {
  const valid = pts.filter((p) => !p.gap && Number.isFinite(p.xMm) && Number.isFinite(p.yMm));
  const N = valid.length;
  if (N < 4) return pts;

  const xs = new Float64Array(N);
  const ys = new Float64Array(N);
  const zs = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    xs[i] = valid[i].xMm;
    ys[i] = valid[i].yMm;
    zs[i] = Math.max(0, valid[i].zMm || 0);
  }

  // Smooth wrist anchor (~16-sample Gaussian) matching PenTop v4's clean sliding/planted training regime
  const r = 16;
  const kern = new Float64Array(2 * r + 1);
  let ksum = 0;
  for (let k = -r; k <= r; k++) ksum += kern[k + r] = Math.exp(-(k * k) / (2 * 14 * 14));
  const xa = new Float64Array(N);
  const ya = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    let sx = 0, sy = 0;
    for (let k = -r; k <= r; k++) {
      const j = Math.max(0, Math.min(N - 1, i + k));
      const w = kern[k + r];
      sx += xs[j] * w;
      sy += ys[j] * w;
    }
    xa[i] = sx / ksum;
    ya[i] = sy / ksum;
  }

  const L = 140.0, rx = 0.43, ry = 0.43, lx = 0.15, ly = 0.50;
  const lz = Math.sqrt(1 - lx * lx - ly * ly);
  const s45 = Math.SQRT1_2;
  const out = [];
  for (let i = 0; i < N; i++) {
    let vx = lx - (xs[i] - xa[i]) / (rx * L);
    let vy = ly - (ys[i] - ya[i]) / (ry * L);
    let vz = lz;
    const vn = Math.hypot(vx, vy, vz) || 1;
    vx /= vn; vy /= vn; vz /= vn;

    const topX = xs[i] + L * vx;
    const topY3 = ys[i] + L * vy;
    const topZ3 = zs[i] + L * vz;
    const shX = topX - 45.0 * vx;
    const shY3 = topY3 - 45.0 * vy;
    const shZ3 = topZ3 - 45.0 * vz;

    const tx = topX / 320;
    const ty = ((topY3 * s45 - topZ3 * s45) * 1.41) / 320;
    const dx = shX - topX;
    const dy = (shY3 * s45 - shZ3 * s45) - (topY3 * s45 - topZ3 * s45);
    const dn = Math.hypot(dx, dy) || 1;
    out.push({
      x: tx,
      y: ty,
      ux: dx / dn,
      uy: dy / dn,
      t: valid[i].t,
      penDown: true,
      gap: false,
    });
  }
  return out;
}

function packLinePoints(pts) {
  const n = pts.length;
  const buf = new Float32Array(n * 6);
  // Subtract first valid timestamp before packing into Float32 so speed stays exact even after hours of page uptime!
  let t0 = 0;
  for (let i = 0; i < n; i++) {
    if (!pts[i].gap && Number.isFinite(pts[i].t)) {
      t0 = pts[i].t;
      break;
    }
  }
  for (let i = 0; i < n; i++) {
    const p = pts[i];
    const b = i * 6;
    const hasU = Number.isFinite(p.ux) && Number.isFinite(p.uy);
    buf[b] = p.x || 0;
    buf[b + 1] = p.y || 0;
    buf[b + 2] = hasU ? p.ux : 0;
    buf[b + 3] = hasU ? p.uy : 1;
    buf[b + 4] = Number.isFinite(p.t) ? p.t - t0 : 0;
    buf[b + 5] = (p.penDown ? 1 : 0) | (p.gap ? 2 : 0) | (hasU ? 4 : 0);
  }
  return buf;
}

function packStereoLinePoints(pts, stride = 5) {
  const n = pts.length;
  const effStride = stride >= 9 ? 9 : 5;
  const buf = new Float32Array(n * effStride);
  let t0 = 0;
  for (let i = 0; i < n; i++) {
    if (!pts[i].gap && Number.isFinite(pts[i].t)) {
      t0 = pts[i].t;
      break;
    }
  }
  for (let i = 0; i < n; i++) {
    const p = pts[i];
    const b = i * effStride;
    const hasD = Number.isFinite(p.dxPage) && Number.isFinite(p.dyPage) && Number.isFinite(p.dzPage);
    buf[b] = Number.isFinite(p.xMm) ? p.xMm : 0;
    buf[b + 1] = Number.isFinite(p.yMm) ? p.yMm : 0;
    buf[b + 2] = Number.isFinite(p.zMm) ? p.zMm : 0;
    buf[b + 3] = Number.isFinite(p.t) ? p.t - t0 : 0;
    buf[b + 4] = (p.penDown ? 1 : 0) | (p.gap ? 2 : 0) | (p.zValid ? 4 : 0) | (hasD ? 8 : 0);
    if (effStride >= 9) {
      buf[b + 5] = hasD ? p.dxPage : 0;
      buf[b + 6] = hasD ? p.dyPage : 0;
      buf[b + 7] = hasD ? p.dzPage : -1;
      buf[b + 8] = Number.isFinite(p.missMm) ? p.missMm : 0.5;
    }
  }
  return buf;
}

/**
 * What camera 1 alone saw of a two-camera line, in the form ingestTracking() stores, so that the one-camera model can read it.
 * Null when the raw frames are missing or do not cover the line (for example while it is still being written).
 */
export function cam1LineOf(line, { width = 1280, height = 720, dt0Ms = null } = {}) {
  const segs = line._stereoSegments || [];
  const rows = segs.flatMap((s) => [...(s.cam1 || []), null]);
  const seen = rows.filter((r) => r?.valid);
  const kept = line.samples.filter((s) => !s.gap);
  if (seen.length < 12 || kept.length < 4) return null;
  if (seen[0].t > kept[0].t + 700 || seen[seen.length - 1].t < kept[kept.length - 1].t - 700) return null;
  // Clip multi-line carriage-return ±250 ms padding on Cam 1 to the stereo line's own time span
  const dt0 = Number.isFinite(dt0Ms) ? dt0Ms : Number(segs[0]?.dt0Ms ?? 0);
  const tLo = kept[0].t - dt0 - 25;
  const tHi = kept[kept.length - 1].t - dt0 + 25;
  const shouldClip = seen[0].t < tLo - 60 || seen[seen.length - 1].t > tHi + 60;
  const clippedValid = shouldClip ? seen.filter((r) => r.t >= tLo && r.t <= tHi) : seen;
  const useClip = shouldClip && clippedValid.length >= 12;
  const samples = [];
  for (const r of rows) {
    if (r?.valid) {
      if (useClip && (r.t < tLo || r.t > tHi)) continue;
      samples.push({
        tx: r.x / width, ty: r.y / width, ux: r.ux, uy: r.uy, angleValid: r.angleValid !== false, t: r.t,
        rawPenDown: true, liftPx: 0, gap: false, aspect: height / width,
      });
    } else if (samples.length && !samples[samples.length - 1].gap) {
      samples.push({ tx: 0, ty: 0, ux: 0, uy: 1, angleValid: false, t: r ? r.t : samples[samples.length - 1].t, rawPenDown: false, liftPx: 0, gap: true });
    }
  }
  return samples.length >= 12 ? { number: line.number, mode: 'mono', samples } : null;
}

export class NeuralPassageRecognizer {
  constructor() {
    this.worker = null;
    this.reqId = 0;
    this.pending = new Map();
    this.meta = null;
    this.activeMode = null; // 'mono' | 'stereo'
    this.threads = 1;
    this.crossOriginIsolated = false;
    this.lexiconSize = 0;
    this.bigramSize = 0;
    this.useLexicon = true;
    this.deepRead = false;
    this.useBothModels = false; // two-camera lines: let the one-camera model read camera 1 as well (0.6 more letters in 100 wrong with the 4-hour two-camera model)
    this.ready = false;
    this.loadingPromise = null;
    this.loadError = null;
  }

  _ensureWorker() {
    if (this.worker) return;
    if (typeof Worker === 'undefined') {
      throw new Error('Web Workers unavailable in this environment');
    }
    this.worker = new Worker('/js/neural-worker.js', { type: 'module' });
    this.worker.addEventListener('message', (ev) => {
      const { id, ok, result, error } = ev.data || {};
      const entry = this.pending.get(id);
      if (!entry) return;
      this.pending.delete(id);
      if (entry.timer) clearTimeout(entry.timer);
      if (ok) entry.resolve(result);
      else entry.reject(new Error(error || 'Worker error'));
    });
    this.worker.addEventListener('error', (err) => {
      const dead = this.worker;
      this.worker = null;
      this.ready = false;
      this.activeMode = null;
      this.meta = null;
      this.loadingPromise = null;
      try {
        dead?.terminate();
      } catch {
        // Ignore terminate errors on crashed worker
      }
      for (const [, entry] of this.pending.entries()) {
        if (entry.timer) clearTimeout(entry.timer);
        entry.reject(new Error(err.message || 'Neural worker crashed'));
      }
      this.pending.clear();
    });
  }

  /** Toggle dual-model decoding; releases partner ONNX session (~180-250 MB WASM RAM) immediately when disabled. */
  setUseBothModels(enabled) {
    this.useBothModels = Boolean(enabled);
    if (!this.useBothModels && this.worker) {
      this._callWorker('releasePartner', {}, [], 5000).catch(() => {});
    }
  }

  _callWorker(type, payload, transfer = [], timeoutMs = 15000) {
    this._ensureWorker();
    const id = ++this.reqId;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (!this.pending.has(id)) return;
        this.pending.delete(id);
        reject(new Error(`Neural worker timed out after ${Math.round(timeoutMs / 1000)}s`));
        // Reset wedged worker so next decode starts cleanly
        this.dispose();
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.worker.postMessage({ id, type, payload }, transfer);
    });
  }

  /** Terminate the Worker and reclaim ~350-400 MB of WASM RAM on low-RAM laptops. */
  dispose() {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    for (const [, entry] of this.pending.entries()) {
      if (entry.timer) clearTimeout(entry.timer);
      entry.reject(new Error('Neural worker disposed'));
    }
    this.pending.clear();
    this.ready = false;
    this.activeMode = null;
    this.meta = null;
    this.loadingPromise = null;
  }

  async init({ loadLexicon = false, mode = 'mono' } = {}) {
    const reqMode = mode === 'stereo' ? 'stereo' : 'mono';
    while (this.loadingPromise) await this.loadingPromise;
    if (this.ready && this.activeMode === reqMode && (!loadLexicon || this.lexiconSize > 0)) return true;

    this.loadingPromise = (async () => {
      try {
        const info = await this._callWorker('init', { loadLexicon, mode: reqMode, both: this.useBothModels }, [], 30000);
        this.meta = info.meta;
        this.activeMode = info.mode || 'mono';
        this.threads = info.threads || 1;
        this.crossOriginIsolated = Boolean(info.crossOriginIsolated);
        this.lexiconSize = info.lexiconSize || 0;
        this.bigramSize = info.bigramSize || 0;
        this.ready = true;
        this.loadError = null;
        return true;
      } catch (err) {
        this.loadError = err.message;
        this.ready = false;
        this.activeMode = null;
        return false;
      } finally {
        this.loadingPromise = null;
      }
    })();

    return this.loadingPromise;
  }

  /**
   * Prepare packed zero-copy Float32Array line points
   * and offload the network and the beam search to the Web Worker.
   * Automatically swaps to the dedicated 12-ch Stereo 3D model when stereo lines are present
   * and falls back cleanly to the virtual-45° mono bridge if the stereo ONNX file is absent.
   * Two-camera lines also carry camera 1's own frames, which the one-camera model reads (useBothModels).
   * cam1Size: { width, height } of the camera 1 picture; only its shape matters.
   */
  async decodeKinematics(kinematics, { zThreshMm = 1.0, cam1Size, stereoCalib } = {}) {
    const hasStereoLines = kinematics.lines.some((l) => l.mode === 'stereo' && l.samples?.length >= 4);
    const desiredMode = hasStereoLines ? 'stereo' : 'mono';
    if (!this.ready || this.activeMode !== desiredMode) {
      const ok = await this.init({ loadLexicon: this.useLexicon, mode: desiredMode });
      if (!ok) return null;
    }

    const stereoF = this.meta?.inFeatures || 12;
    const useNativeStereo = hasStereoLines && this.activeMode === 'stereo' && (stereoF === 12 || stereoF === 18);
    const isV4 = (this.meta?.inFeatures || 11) >= 19;
    const savedLever = kinematics.config.leverLengthPx;
    const savedInvertY = Boolean(kinematics.config.invertY);
    const savedYGain = kinematics.config.yGain;
    const yGain = hasStereoLines ? 1.41 : Number(savedYGain) || 1.41;

    const candidateSpecs = useNativeStereo
      ? this.deepRead
        ? [
            { leverPx: 0, flat: false, nativeStereo: true, zThreshMm: Math.max(0.65, zThreshMm - 0.25) },
            { leverPx: 0, flat: false, nativeStereo: true, zThreshMm },
            { leverPx: 0, flat: false, nativeStereo: true, zThreshMm: Math.min(2.4, zThreshMm + 0.25) },
          ]
        : [{ leverPx: 0, flat: false, nativeStereo: true, zThreshMm }]
      : hasStereoLines
        ? [{ leverPx: 0, flat: false, virtualStereo: true }]
        : isV4
          ? this.deepRead
            ? [
                { leverPx: 0, flat: savedInvertY, ignoreCalibration: true },
                { leverPx: 0, flat: !savedInvertY, ignoreCalibration: true },
              ]
            : [{ leverPx: 0, flat: savedInvertY, ignoreCalibration: true }]
          : kinematics.calibration?.isCalibrated
            ? [{ leverPx: savedLever, flat: savedInvertY }]
            : this.deepRead
              ? [
                  { leverPx: 0, flat: savedInvertY },
                  { leverPx: 24, flat: savedInvertY },
                  { leverPx: 48, flat: savedInvertY },
                ]
              : [{ leverPx: 0, flat: savedInvertY }];

    const lineCandidates = [];
    const transfers = [];
    try {
      for (const line of kinematics.lines) {
        if (line.samples?.length >= 4 && (!hasStereoLines || line.mode === 'stereo')) {
          lineCandidates.push({ lineNumber: line.number, candidates: [], line });
        }
      }
      for (const spec of candidateSpecs) {
        if (
          !spec.nativeStereo &&
          !spec.virtualStereo &&
          (spec.leverPx !== kinematics.config.leverLengthPx || spec.flat !== Boolean(kinematics.config.invertY))
        ) {
          kinematics.setConfig({ leverLengthPx: spec.leverPx, invertY: spec.flat });
        }
        for (const job of lineCandidates) {
          let procPts = kinematics.getProcessedLinePoints(job.line, 'projected', {
            forNeural: true,
            ignoreCalibration: Boolean(spec.ignoreCalibration),
          });
          let packed;
          if (spec.nativeStereo && job.line.mode === 'stereo') {
            packed = packStereoLinePoints(procPts, stereoF >= 18 ? 9 : 5);
          } else {
            if (spec.virtualStereo && job.line.mode === 'stereo') {
              procPts = metricStereoToVirtualV4(procPts);
            }
            packed = packLinePoints(procPts);
          }
          transfers.push(packed.buffer);
          job.candidates.push({
            leverPx: spec.leverPx,
            flat: spec.flat,
            yGain,
            zThreshMm: spec.zThreshMm ?? zThreshMm,
            packed,
          });
        }
      }
      if (useNativeStereo && this.useBothModels && this.useLexicon) {
        let cam1Flat = savedInvertY;
        let cam1YGain = Number(savedYGain) || 1.41;
        const ey = stereoCalib?.ey;
        if (ey && ey.length === 3 && Math.abs(ey[1]) > 0.1) {
          if (ey[1] < -0.1) {
            cam1Flat = true;
            cam1YGain = 2.37;
          } else {
            cam1Flat = false;
            cam1YGain = 1.41;
          }
        }
        if (
          kinematics.config.leverLengthPx !== 0 ||
          Boolean(kinematics.config.invertY) !== cam1Flat ||
          Number(kinematics.config.yGain) !== cam1YGain
        ) {
          kinematics.setConfig({ leverLengthPx: 0, invertY: cam1Flat, yGain: cam1YGain });
        }
        for (const job of lineCandidates) {
          const line = job.line.mode === 'stereo' ? cam1LineOf(job.line, cam1Size) : null;
          if (!line) continue;
          const packed = packLinePoints(kinematics.getProcessedLinePoints(line, 'projected', { forNeural: true, ignoreCalibration: true }));
          transfers.push(packed.buffer);
          job.cam1 = { packed, yGain: cam1YGain, flat: cam1Flat };
        }
      }
      for (const job of lineCandidates) delete job.line;
    } finally {
      if (
        kinematics.config.leverLengthPx !== savedLever ||
        Boolean(kinematics.config.invertY) !== savedInvertY ||
        kinematics.config.yGain !== savedYGain
      ) {
        kinematics.setConfig({ leverLengthPx: savedLever, invertY: savedInvertY, yGain: savedYGain });
      }
    }

    if (lineCandidates.length === 0) return null;
    const res = await this._callWorker(
      'decode',
      {
        lineCandidates,
        useLexicon: this.useLexicon,
        yGain,
        flat: hasStereoLines ? false : savedInvertY,
        zThreshMm,
        mode: useNativeStereo ? 'stereo' : 'mono',
      },
      transfers,
      lineCandidates.some((job) => job.cam1) ? 30000 : 15000 // the second model may have to load first
    );
    if (res && typeof res.lexiconSize === 'number' && res.lexiconSize > 0) {
      this.lexiconSize = res.lexiconSize;
    }
    if (res && typeof res.bigramSize === 'number' && res.bigramSize > 0) {
      this.bigramSize = res.bigramSize;
    }
    return res;
  }
}
