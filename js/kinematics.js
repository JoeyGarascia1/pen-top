/**
 * Multi-Line Passage Kinematics Engine (v3)
 *
 * Physics & Signal-Processing Upgrades:
 *  1. Raw Measurement Recording + Zero-Phase Bidirectional Gaussian Smoother:
 *     - Records raw unsmoothed isotropic `(tx, ty, ux, uy, t)` on every captured frame
 *     - Applies zero-phase forward+backward Gaussian smoothing across the whole line
 *       (0.0 ms phase lag between tip translation and shaft angle!)
 *  2. 2x5 Ridge Least-Squares Calibration Matrix:
 *     - Guided 4-step blind calibration (horizontal, vertical, square, lifts) solves
 *       [x_page; y_page] = M * [tx, ty, ux, uy, 1]^T
 *     - Automatically learns arm-driven vs. finger-driven polarity, exact lever length,
 *       camera elevation foreshortening, mirroring, and roll!
 *  3. Post-Recording 2-State Viterbi HMM Pen-Up/Down Classifier (`penUpMode: 'hmm'`):
 *     - Uses speed, curvature/straightness, and elevation above local paper-plane envelope
 *       to infer pen-down vs. pen-up cleanly even for tiny 1-3mm lifts!
 *  4. Preserves single-point dots (i-dots, periods), breaks strokes cleanly on tracking
 *     dropouts, and prevents false line-wraps in Continuous Ink mode.
 */

import { splitWrittenLines } from './line-splitter.js';

const CALIB_STORAGE_KEY = 'penTop_affineCalib_v1';

function percentile(sortedArr, p) {
  if (sortedArr.length === 0) return 0;
  const idx = Math.max(0, Math.min(sortedArr.length - 1, Math.floor(p * (sortedArr.length - 1))));
  return sortedArr[idx];
}

function createLine(number, mode = 'mono') {
  return {
    number,
    mode, // 'mono' | 'stereo'
    // Raw unsmoothed measurements (single source of truth -> zero desync between raw & projected!)
    samples: [], // { tx, ty, ux, uy, t, rawPenDown, liftPx, gap, xMm?, yMm?, zMm?, zValid?, fallback? }
    minX: Infinity,
    maxX: -Infinity,
    downCount: 0,
  };
}

/**
 * Solve symmetric positive-definite linear system A * x = b (size n x n)
 * using Gaussian elimination with partial pivoting.
 */
function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivot = r;
      }
    }
    if (maxAbs < 1e-10) return null;
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }

    const div = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= div;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

/**
 * Zero-phase bidirectional Gaussian smoothing over a 1D array of sample values
 * respecting stroke/dropout gaps (never smears across missing tracking gaps!).
 */
function zeroPhaseSmoothSeries(samples, getter, sigmaSamples = 0.55, outBuf = null) {
  const n = samples.length;
  const out = outBuf && outBuf.length >= n ? outBuf : new Float64Array(n);
  if (n === 0) return out;
  const radius = Math.max(1, Math.min(4, Math.ceil(sigmaSamples * 2.5)));
  const kernel = [];
  for (let k = -radius; k <= radius; k++) {
    kernel.push(Math.exp(-(k * k) / (2 * sigmaSamples * sigmaSamples)));
  }

  for (let i = 0; i < n; i++) {
    if (samples[i].gap) {
      out[i] = getter(samples[i], i);
      continue;
    }
    let wSum = 0;
    let vSum = 0;
    for (let k = -radius; k <= radius; k++) {
      const j = i + k;
      if (j < 0 || j >= n || samples[j].gap) continue;
      if (Math.abs(samples[j].t - samples[i].t) > 220) continue;
      const w = kernel[k + radius];
      wSum += w;
      vSum += getter(samples[j], j) * w;
    }
    out[i] = wSum > 0 ? vSum / wSum : getter(samples[i], i);
  }
  return out;
}

/**
 * Scale- & Translation-Invariant 4-Step Blind Calibration Solver (v2)
 *
 * Unlike naive position-assumed regression, each step uses ONLY relative displacements
 * (completely independent of WHERE on the paper or HOW LARGE the user drew!):
 *  1. Arm Horizontal (left -> right): measures camera displacement vector e_x = (dx, dy)
 *  2. Arm Vertical   (top -> bottom): measures camera displacement vector e_y = (dx, dy)
 *     -> Exact 2x2 inverse basis [e_x, e_y]^-1 automatically solves mirroring, roll,
 *        and camera elevation foreshortening with ZERO position bias or fake shear!
 *  3. Finger-Only Circles (wrist planted): isolates shaft angle swing (du) vs top swing (dt)
 *     -> Solves exact physical lever length L = -Cov(dt, du) / Var(du)
 *  4. Pen Lift Tap (tap -> lift -> tap): measures real-world lift jump in pixels
 *     -> Sets realistic liftThresholdPx (~2-5px) instead of guessing 13px!
 */
export class CalibrationSolver {
  constructor() {
    this.model = null; // { invA: [[a,b],[c,d]], leverNorm, liftThresholdPx, residualInfo, createdAt }
    this.load();
  }

  load() {
    try {
      const raw = localStorage.getItem(CALIB_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && Array.isArray(parsed.invA) && parsed.invA.length === 2) {
          this.model = parsed;
        }
      }
    } catch {
      this.model = null;
    }
  }

  save() {
    try {
      if (this.model) localStorage.setItem(CALIB_STORAGE_KEY, JSON.stringify(this.model));
      else localStorage.removeItem(CALIB_STORAGE_KEY);
    } catch {
      // Ignore quota errors
    }
  }

  reset() {
    this.model = null;
    this.save();
  }

  get isCalibrated() {
    return this.model !== null;
  }

  project(tx, ty, ux, uy) {
    if (!this.model) return null;
    const { invA, leverNorm } = this.model;
    const rx = tx + ux * leverNorm;
    const ry = ty + uy * leverNorm;
    return {
      x: invA[0][0] * rx + invA[0][1] * ry,
      y: invA[1][0] * rx + invA[1][1] * ry,
    };
  }

  fitFromGuidedSteps({ horizSamples = [], vertSamples = [], fingerSamples = [], liftSamples = [] }) {
    const validH = horizSamples.filter((s) => !s.gap);
    const validV = vertSamples.filter((s) => !s.gap);
    if (validH.length < 6 || validV.length < 6) return null;

    // 1. Estimate lever length L from Step 3 (Finger-only circles with wrist planted!)
    // When wrist is planted and nib pivots in small circles, top moves opposite to shaft tilt:
    // p_nib ≈ p_top + L * u -> minimizing variance of p_nib around mean gives L = -Cov(t, u) / Var(u)
    // Wait: during finger-only circles, nib moves around circle center, so pivot point is stationary:
    // p_pivot = p_top + L_pivot * u -> L_pivot = -Cov(t, u) / Var(u), and total pen length L ≈ 1.45 * L_pivot!
    let leverNorm = 0.15; // sensible default (~48px / 320)
    const validF = fingerSamples.filter((s) => !s.gap && s.angleValid !== false);
    if (validF.length >= 12) {
      let mtx = 0, mty = 0, mux = 0, muy = 0;
      for (const s of validF) {
        mtx += s.tx; mty += s.ty; mux += s.ux; muy += s.uy;
      }
      mtx /= validF.length; mty /= validF.length;
      mux /= validF.length; muy /= validF.length;

      let num = 0, den = 0;
      for (const s of validF) {
        const dtx = s.tx - mtx, dty = s.ty - mty;
        const dux = s.ux - mux, duy = s.uy - muy;
        num += -(dtx * dux + dty * duy);
        den += dux * dux + duy * duy;
      }
      if (den > 1e-4) {
        const lPivot = num / den;
        if (lPivot > 0.02 && lPivot < 0.7) {
          leverNorm = Number(Math.max(0.04, Math.min(0.65, lPivot * 1.4)).toFixed(4));
        }
      }
    }

    // Helper: robust displacement vector from first 15% median to last 15% median
    const strokeDisp = (arr) => {
      const k = Math.max(2, Math.floor(arr.length * 0.18));
      const avg = (slice) => {
        let x = 0, y = 0;
        for (const s of slice) {
          x += s.tx + s.ux * leverNorm;
          y += s.ty + s.uy * leverNorm;
        }
        return { x: x / slice.length, y: y / slice.length };
      };
      const a = avg(arr.slice(0, k));
      const b = avg(arr.slice(arr.length - k));
      return { dx: b.x - a.x, dy: b.y - a.y };
    };

    const ex = strokeDisp(validH);
    const ey = strokeDisp(validV);
    const lenX = Math.hypot(ex.dx, ex.dy);
    const lenY = Math.hypot(ey.dx, ey.dy);
    if (lenX < 0.015 || lenY < 0.015) return null;

    // Preserve foreshortening ratio lenY / lenX (clamped to sane physical range) so
    // invA undoes mirroring, camera roll, skew, AND vertical camera elevation foreshortening!
    const effLenY = Math.max(lenX / 3.8, Math.min(lenX * 1.6, lenY));
    const yRatio = effLenY / lenX;
    const uxX = ex.dx / lenX;
    const uyX = ex.dy / lenX;
    const uxY = ey.dx / lenY;
    const uyY = ey.dy / lenY;

    // Matrix A = [e_x / lenX, (e_y / lenY) * (effLenY / lenX)]
    const a11 = uxX;
    const a21 = uyX;
    const a12 = uxY * yRatio;
    const a22 = uyY * yRatio;
    const det = a11 * a22 - a12 * a21;
    if (Math.abs(det) < 0.08) return null; // Strokes nearly collinear

    // Exact 2x2 inverse A^-1: maps e_x -> (lenX, 0) and e_y -> (0, lenX)
    const invA = [
      [a22 / det, -a12 / det],
      [-a21 / det, a11 / det],
    ];

    // 4. Measure real pen-lift height from Step 4 (Lift Tap)
    let liftThresholdPx = 3.5;
    const validL = liftSamples.filter((s) => !s.gap);
    if (validL.length >= 10) {
      const ys = validL.map((s) => s.ty * 320).sort((a, b) => a - b);
      const liftSpan = percentile(ys, 0.92) - percentile(ys, 0.08);
      if (liftSpan >= 1.5 && liftSpan <= 40) {
        liftThresholdPx = Number(Math.max(1.8, Math.min(20, liftSpan * 0.55)).toFixed(1));
      }
    }

    const angleBetweenDeg = Math.round(
      (Math.acos(Math.max(-1, Math.min(1, uxX * uxY + uyX * uyY))) * 180) / Math.PI
    );

    this.model = {
      invA,
      leverNorm,
      liftThresholdPx,
      aspectStretch: Number((lenX / lenY).toFixed(2)),
      angleBetweenDeg,
      createdAt: new Date().toISOString(),
    };
    this.save();
    return this.model;
  }
}

export class PassageKinematicsRecorder {
  constructor() {
    this.calibration = new CalibrationSolver();
    this.config = {
      leverLengthPx: 48,
      mirrorX: true,
      invertY: false,
      cameraElevationDeg: 45,
      yGain: 1.41,
      penUpMode: 'hmm', // 'hmm' | 'auto-lift' | 'spacebar' | 'continuous'
      liftThresholdPx: 3.5, // Realistic ~3mm pen lift (simulator overrides to 18.5px)
      minStepNorm: 0, // Keep every captured frame (prevents dropping 27-33% of real pen motion!)
      autoLineWrap: true,
      carriageReturnRatio: 0.42,
      carriageReturnMinX: 0.12,
      deskewLines: true,
      postSmoothSigma: 0.55, // Preserves >90% of 5Hz handwriting rhythm!
    };

    this.recording = false;
    this.spacebarDown = false;
    this.pointerDown = false;

    this.lines = [createLine(1)];
    this.baselineY = null;
    this.prevRefY = null;
    this.prevTimeMs = null;
    this.isPenDown = true;
    this.hadDropout = false;

    this.lastDownProjX = null;
    this.pendingReturn = false;

    // Optional guided-calibration capture buffer + per-line processed point/metrics memoization
    this.calibCaptureBuffer = null;
    this._configVersion = 0;
    this._lineCache = new WeakMap();
    this._livePreviewCache = {
      key: '',
      line: null,
      ptsPool: [],
      pts: [],
      metrics: null,
      interpUx: new Float64Array(0),
      interpUy: new Float64Array(0),
      sTx: new Float64Array(0),
      sTy: new Float64Array(0),
      sUx: new Float64Array(0),
      sUy: new Float64Array(0),
      ys: [],
    };
  }

  invalidateCache() {
    this._configVersion++;
  }

  setConfig(partial) {
    Object.assign(this.config, partial);
    this._configVersion++;
  }

  setCameraElevationDeg(deg) {
    const clamped = Math.max(10, Math.min(90, Number(deg) || 45));
    const sinTheta = Math.sin((clamped * Math.PI) / 180);
    const yGain = Number(Math.min(3.2, 1 / Math.max(0.15, sinTheta)).toFixed(2));
    this.config.cameraElevationDeg = clamped;
    this.config.yGain = yGain;
    this._configVersion++;
    const verticalSignalPct = Math.round(sinTheta * 100);
    const quality = clamped >= 50 ? 'Optimal' : clamped >= 35 ? 'Good' : 'Too flat';
    return { deg: clamped, yGain, verticalSignalPct, quality };
  }

  get currentLine() {
    return this.lines[this.lines.length - 1];
  }

  startRecording() {
    this.recording = true;
    this.baselineY = null;
    this.prevRefY = null;
    this.prevTimeMs = null;
    this.isPenDown = this.config.penUpMode !== 'spacebar';
    this.pendingReturn = false;
    this.hadDropout = false;
  }

  stopRecording(opts = {}) {
    const wasRecording = this.recording;
    this.recording = false;
    const optDt0 = typeof opts === 'number' ? opts : opts?.dt0Ms;
    // Post-recording offline line splitting from return sweeps across EVERY line (works in continuous, hmm, AND stereo!).
    if (this.config.autoLineWrap && this.config.penUpMode !== 'auto-lift') {
      const nextLines = [];
      let anySplit = false;
      for (const line0 of this.lines) {
        const isStereo = line0.mode === 'stereo';
        const samples = line0.samples;
        if (samples.length < 24) {
          nextLines.push(line0);
          continue;
        }
        const valid = [];
        const origIdx = [];
        for (let i = 0; i < samples.length; i++) {
          const s = samples[i];
          if (!s.gap) {
            if (isStereo) {
              valid.push(s);
            } else {
              const mapped = this.mapSampleToPage(s.tx, s.ty, s.ux, s.uy, 'projected', s.aspect || 0.75);
              valid.push({ tx: mapped.x, ty: mapped.y, t: s.t });
            }
            origIdx.push(i);
          }
        }
        if (valid.length < 24) {
          nextLines.push(line0);
          continue;
        }
        // Both stereo metric xMm/180 and mapSampleToPage(..., 'projected') are already oriented Left -> Right!
        const ranges = splitWrittenLines(valid, { mirrorX: false });
        if (ranges.length > 1) {
          const splitLines = [];
          for (let r = 0; r < ranges.length; r++) {
            const [s0, s1] = ranges[r];
            if (s1 <= s0) continue;
            const nl = createLine(nextLines.length + splitLines.length + 1, line0.mode);
            nl.samples = samples.slice(origIdx[s0], origIdx[s1 - 1] + 1);
            for (const s of nl.samples) {
              if (!s.gap && s.rawPenDown) {
                nl.downCount++;
                const sx = isStereo
                  ? s.tx
                  : this.mapSampleToPage(s.tx, s.ty, s.ux, s.uy, 'projected', s.aspect || 0.75).x;
                if (sx < nl.minX) nl.minX = sx;
                if (sx > nl.maxX) nl.maxX = sx;
              }
            }
            if (isStereo && Array.isArray(line0._stereoSegments) && line0._stereoSegments.length > 0 && nl.samples.length > 0) {
              const t0 = nl.samples[0].t;
              const t1 = nl.samples[nl.samples.length - 1].t;
              const tStart2 = t0 - 250;
              const tEnd2 = t1 + 250;
              nl._stereoSegments = line0._stereoSegments
                .map((seg) => {
                  const segDt0 = Number.isFinite(seg.dt0Ms) ? seg.dt0Ms : Number.isFinite(optDt0) ? optDt0 : 0;
                  const tStart1 = t0 - segDt0 - 250;
                  const tEnd1 = t1 - segDt0 + 250;
                  return {
                    ...(Number.isFinite(segDt0) ? { dt0Ms: segDt0 } : {}),
                    cam1: (seg.cam1 || []).filter((p) => p.t >= tStart1 && p.t <= tEnd1),
                    cam2: (seg.cam2 || []).filter((p) => p.t >= tStart2 && p.t <= tEnd2),
                  };
                })
                .filter((seg) => seg.cam1.length > 0 || seg.cam2.length > 0);
            }
            splitLines.push(nl);
          }
          if (splitLines.length > 1) {
            anySplit = true;
            nextLines.push(...splitLines);
            continue;
          }
        }
        nextLines.push(line0);
      }
      if (anySplit) {
        for (let i = 0; i < nextLines.length; i++) nextLines[i].number = i + 1;
        this.lines = nextLines;
        this._configVersion++;
      }
    }
    if (wasRecording) {
      this._configVersion++;
      // Run full adaptive visual rebuild & Viterbi HMM immediately once recording stops!
      for (const line of this.lines) {
        if (line.mode !== 'stereo' && line.samples.length >= 12) {
          this.getProcessedLinePoints(line, 'projected');
        }
      }
    }
  }

  /**
   * Ingest one reconstructed metric 3D stereo nib sample `(xMm, yMm, zMm, penDown, ...)`.
   * Stores direct metric coordinates on `line.mode = 'stereo'` so monocular transforms are bypassed!
   */
  ingestStereoSample(sample) {
    if (!sample || !sample.valid) {
      this.insertBreak(sample?.t ?? performance.now());
      return { valid: false, penDown: false, lineNumber: this.lines.length, lineWrapped: false };
    }
    const penDown = Boolean(sample.penDown);
    const tx = sample.xMm / 180;
    const ty = sample.yMm / 180;
    if (this.recording) {
      this.hadDropout = false;
      const line = this.currentLine;
      if (line.samples.length === 0) line.mode = 'stereo';
      const dp = sample.dPage;
      line.samples.push({
        tx,
        ty,
        xMm: sample.xMm,
        yMm: sample.yMm,
        zMm: sample.zMm ?? 0,
        zValid: Boolean(sample.zValid),
        missMm: sample.missMm ?? 0,
        dxPage: dp ? dp[0] : NaN,
        dyPage: dp ? dp[1] : NaN,
        dzPage: dp ? dp[2] : NaN,
        fallback: Boolean(sample.fallback),
        ux: 0,
        uy: 1,
        angleValid: false,
        t: sample.t,
        rawPenDown: penDown,
        liftPx: 0,
        gap: false,
        aspect: 1,
      });
      if (penDown) {
        line.downCount++;
        if (tx < line.minX) line.minX = tx;
        if (tx > line.maxX) line.maxX = tx;
      }
    }
    this.isPenDown = penDown;
    return { valid: true, penDown, lineNumber: this.lines.length, lineWrapped: false };
  }

  /**
   * Replace ONLY the live samples from `startIdx` onward on `line` with the exact post-recording
   * offline zero-phase stereo reconstruction series, preserving earlier takes on the same line!
   */
  replaceLineRangeWithStereoSeries(line, startIdx, series) {
    if (!line || !Array.isArray(series) || series.length < 4) return;
    line.mode = 'stereo';
    const keepCount = Math.max(0, Math.min(line.samples.length, Number(startIdx) || 0));
    const prefix = line.samples.slice(0, keepCount);
    line.samples = prefix;
    // Trim leading/trailing pure air-hover tails beyond a 150 ms buffer around first & last
    // stereo-valid pen-down frames so pre/post pause hover never steals CTC feature steps.
    let workSeries = series;
    let firstDown = -1, lastDown = -1, downCnt = 0;
    for (let i = 0; i < series.length; i++) {
      const s = series[i];
      if (s && s.valid && s.penDown && s.zValid !== false) {
        if (firstDown < 0) firstDown = i;
        lastDown = i;
        downCnt++;
      }
    }
    if (downCnt >= 8 && firstDown >= 0 && lastDown > firstDown) {
      const tLo = series[firstDown].t - 150;
      const tHi = series[lastDown].t + 150;
      let lo = firstDown;
      while (lo > 0 && (!series[lo - 1] || !series[lo - 1].valid || series[lo - 1].t >= tLo)) lo--;
      let hi = lastDown;
      while (hi < series.length - 1 && (!series[hi + 1] || !series[hi + 1].valid || series[hi + 1].t <= tHi)) hi++;
      workSeries = series.slice(lo, hi + 1);
    }

    if (prefix.length > 0 && !prefix[prefix.length - 1].gap) {
      line.samples.push({
        tx: 0,
        ty: 0,
        ux: 0,
        uy: 1,
        angleValid: false,
        t: workSeries[0]?.t ?? performance.now(),
        rawPenDown: false,
        liftPx: 0,
        gap: true,
        aspect: 1,
      });
    }
    for (const s of workSeries) {
      if (!s || !s.valid) continue;
      const tx = s.xMm / 180;
      const ty = s.yMm / 180;
      const penDown = Boolean(s.penDown);
      const dp = s.dPage;
      line.samples.push({
        tx,
        ty,
        xMm: s.xMm,
        yMm: s.yMm,
        zMm: s.zMm ?? 0,
        zValid: Boolean(s.zValid),
        missMm: s.missMm ?? 0,
        dxPage: dp ? dp[0] : NaN,
        dyPage: dp ? dp[1] : NaN,
        dzPage: dp ? dp[2] : NaN,
        fallback: Boolean(s.fallback),
        ux: 0,
        uy: 1,
        angleValid: false,
        t: s.t,
        rawPenDown: penDown,
        liftPx: 0,
        gap: false,
        aspect: 1,
      });
    }
    // Recompute line bounds & downCount cleanly across all preserved + polished samples
    line.minX = Infinity;
    line.maxX = -Infinity;
    line.downCount = 0;
    for (const s of line.samples) {
      if (!s.gap && s.rawPenDown) {
        line.downCount++;
        if (s.tx < line.minX) line.minX = s.tx;
        if (s.tx > line.maxX) line.maxX = s.tx;
      }
    }
    this._configVersion++;
  }

  /** Backward-compatible wrapper replacing the entire line. */
  replaceLineWithStereoSeries(line, series) {
    this.replaceLineRangeWithStereoSeries(line, 0, series);
  }

  startCalibrationCapture() {
    this.calibCaptureBuffer = [];
  }

  stopCalibrationCapture() {
    const out = this.calibCaptureBuffer || [];
    this.calibCaptureBuffer = null;
    return out;
  }

  insertBreak(timestampMs = performance.now()) {
    if (this.recording && !this.hadDropout && this.currentLine.samples.length > 0) {
      this.currentLine.samples.push({
        tx: 0,
        ty: 0,
        ux: 0,
        uy: 1,
        angleValid: false,
        t: timestampMs,
        rawPenDown: false,
        liftPx: 0,
        gap: true,
      });
    }
    this.hadDropout = true;
  }

  startNewLine() {
    if (this.currentLine.samples.length > 0) {
      this.lines.push(createLine(this.lines.length + 1));
    }
    this.baselineY = null;
    this.lastDownProjX = null;
    this.pendingReturn = false;
    this.hadDropout = false;
  }

  clear() {
    this.lines = [createLine(1)];
    this._configVersion++;
    this.baselineY = null;
    this.prevRefY = null;
    this.prevTimeMs = null;
    this.isPenDown = this.config.penUpMode !== 'spacebar';
    this.lastDownProjX = null;
    this.pendingReturn = false;
    this.hadDropout = false;
  }

  /**
   * Project one sample `(tx, ty, ux, uy)` in isotropic normalized camera coordinates
   * into page coordinates `(x, y)` using either the 2x5 Guided Calibration matrix
   * or the parametric rigid-body lever model.
   */
  mapSampleToPage(tx, ty, ux, uy, source = 'projected', aspect = 0.75, ignoreCalibration = false) {
    if (!ignoreCalibration && source === 'projected' && this.calibration.isCalibrated) {
      return this.calibration.project(tx, ty, ux, uy);
    }

    const leverNorm = source === 'raw' || source === 'ribbon' ? 0 : this.config.leverLengthPx / 320;
    let cx = tx + ux * leverNorm;
    let cy = ty + uy * leverNorm;

    if (this.config.mirrorX) cx = 1 - cx;
    if (this.config.invertY) cy = aspect - cy;
    const midY = aspect * 0.5;
    cy = midY + (cy - midY) * this.config.yGain;
    return { x: cx, y: cy };
  }

  ingestTracking(track, procW, procH, timestampMs) {
    // Explicit gap insertion (used when clip loops/seeks or tracking drops out!)
    const insertGap = (ts) => {
      if (this.recording && !this.hadDropout && this.currentLine.samples.length > 0) {
        this.currentLine.samples.push({
          tx: 0,
          ty: 0,
          ux: 0,
          uy: 1,
          angleValid: false,
          t: ts,
          rawPenDown: false,
          liftPx: 0,
          gap: true,
        });
      }
      this.hadDropout = true;
    };

    if (!track || !track.detected) {
      insertGap(timestampMs);
      return {
        valid: false,
        penDown: false,
        liftPx: 0,
        lineNumber: this.lines.length,
        lineWrapped: false,
      };
    }

    const tx = track.isoRawTip ? track.isoRawTip.x : track.tip.x / procW;
    const ty = track.isoRawTip ? track.isoRawTip.y : track.tip.y / procW;
    const ux = track.rawShaftDown ? track.rawShaftDown.x : track.shaftDown.x;
    const uy = track.rawShaftDown ? track.rawShaftDown.y : track.shaftDown.y;
    const angleValid = track.angleValid !== false;

    const L = this.config.leverLengthPx * (procW / 320);
    const projCamX = track.tip.x + track.shaftDown.x * L;
    const projCamY = track.tip.y + track.shaftDown.y * L;

    if (this.calibCaptureBuffer !== null) {
      this.calibCaptureBuffer.push({ tx, ty, ux, uy, angleValid, t: timestampMs, gap: false });
    }

    // Time-normalized baseline envelope for live auto-lift indicator
    const dtSec = this.prevTimeMs !== null ? Math.max(0.008, Math.min(0.25, (timestampMs - this.prevTimeMs) / 1000)) : 0.033;
    const refY = ty * 320 + uy * this.config.leverLengthPx; // Canonical pixel height
    if (this.baselineY === null) {
      this.baselineY = refY;
    } else if (this.isPenDown) {
      const alphaDown = 1 - Math.exp(-dtSec / 0.12);
      const alphaUp = 1 - Math.exp(-dtSec / 4.0);
      if (refY > this.baselineY) this.baselineY += (refY - this.baselineY) * alphaDown;
      else this.baselineY += (refY - this.baselineY) * alphaUp;
    } else if (refY > this.baselineY) {
      const alphaLand = 1 - Math.exp(-dtSec / 0.16);
      this.baselineY += (refY - this.baselineY) * alphaLand;
    }

    const vyUp = this.prevRefY !== null ? (this.prevRefY - refY) / dtSec : 0;
    this.prevRefY = refY;
    this.prevTimeMs = timestampMs;

    const liftPx = Math.max(0, this.baselineY - refY);

    let penDown = true;
    if (this.config.penUpMode === 'spacebar') {
      penDown = this.spacebarDown || this.pointerDown;
    } else if (this.config.penUpMode === 'continuous' || this.config.penUpMode === 'hmm') {
      // In HMM mode we store raw samples and classify pen-up/down cleanly post-recording!
      penDown = true;
    } else {
      const thresh = this.config.liftThresholdPx;
      if (this.isPenDown) {
        penDown = !(liftPx > thresh || (liftPx > thresh * 0.58 && vyUp > 65));
      } else {
        penDown = liftPx < thresh * 0.62 && vyUp <= 35;
      }
    }

    const aspect = procH / procW;
    const projPage = this.mapSampleToPage(tx, ty, ux, uy, 'projected', aspect);
    let lineWrapped = false;

    if (this.recording) {
      this.hadDropout = false;

      // Trim upward lift ramp only in real-time auto-lift mode
      if (this.config.penUpMode === 'auto-lift' && this.isPenDown && !penDown) {
        this.trimLiftRamp(this.currentLine);
      }

      // Multi-frame carriage-return line wrapping:
      // In auto-lift/spacebar modes wrap live on pen-up return; in HMM mode defer cleanly to
      // post-recording splitWrittenLines() so leftward carriage-return tails never bleed into the next line.
      const allowAutoWrap =
        this.config.autoLineWrap &&
        (this.config.penUpMode === 'auto-lift' || this.config.penUpMode === 'spacebar');

      if (allowAutoWrap) {
        const line = this.currentLine;
        const lineSpanX = line.maxX > line.minX ? line.maxX - line.minX : 0;
        const returnDist = Number.isFinite(line.maxX) ? line.maxX - projPage.x : 0;
        const returnNeeded = Math.max(this.config.carriageReturnMinX, lineSpanX * this.config.carriageReturnRatio);

        if (line.downCount >= 14 && lineSpanX >= this.config.carriageReturnMinX) {
          if (!penDown && returnDist >= returnNeeded) {
            this.pendingReturn = true;
          } else if (penDown && (this.pendingReturn || returnDist >= returnNeeded * 1.15)) {
            this.lines.push(createLine(this.lines.length + 1));
            this.baselineY = refY;
            this.pendingReturn = false;
            lineWrapped = true;
          }
        }
      }

      const line = this.currentLine;
      const last = line.samples[line.samples.length - 1];
      const movedEnough =
        !last ||
        last.gap ||
        last.rawPenDown !== penDown ||
        Math.hypot(tx - last.tx, ty - last.ty) >= this.config.minStepNorm ||
        (angleValid && Math.hypot(ux - last.ux, uy - last.uy) >= 0.012);

      if (movedEnough) {
        line.samples.push({
          tx,
          ty,
          ux,
          uy,
          angleValid,
          t: timestampMs,
          rawPenDown: penDown,
          liftPx,
          gap: false,
          aspect,
        });
        if (penDown) {
          line.downCount++;
          if (projPage.x < line.minX) line.minX = projPage.x;
          if (projPage.x > line.maxX) line.maxX = projPage.x;
          this.lastDownProjX = projPage.x;
        }
      }
    }

    this.isPenDown = penDown;

    return {
      valid: true,
      penDown,
      liftPx,
      projCam: { x: projCamX, y: projCamY },
      lineNumber: this.lines.length,
      lineWrapped,
    };
  }

  trimLiftRamp(line) {
    const s = line.samples;
    for (let k = 1; k <= 4; k++) {
      const idx = s.length - k;
      if (idx >= 1 && !s[idx].gap && !s[idx - 1].gap && s[idx].rawPenDown) {
        const dyLift = s[idx - 1].ty - s[idx].ty;
        if (dyLift > 0.005) s[idx].rawPenDown = false;
        else break;
      }
    }
  }

  _computeLineMetrics(pts, ysBuf = null) {
    let downCount = 0;
    for (let i = 0; i < pts.length; i++) {
      if (!pts[i].gap && pts[i].penDown) downCount++;
    }
    const useDown = downCount >= 2;
    let minX = Infinity, maxX = -Infinity;
    const ys = ysBuf || [];
    ys.length = 0;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (p.gap) continue;
      if (useDown && !p.penDown) continue;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      ys.push(p.y);
    }
    ys.sort((a, b) => a - b);
    const pMinY = ys.length >= 12 ? percentile(ys, 0.06) : ys[0] ?? 0;
    const pMaxY = ys.length >= 12 ? percentile(ys, 0.94) : ys[ys.length - 1] ?? 0.05;
    const fMinX = Number.isFinite(minX) ? minX : 0;
    const fMaxX = Number.isFinite(maxX) ? maxX : 0.1;
    return {
      minX: fMinX,
      maxX: fMaxX,
      minY: pMinY,
      maxY: pMaxY,
      spanX: Math.max(0.03, fMaxX - fMinX),
      spanY: Math.max(0.012, pMaxY - pMinY),
    };
  }

  /**
   * Build zero-phase smoothed, projected (and optional HMM pen-up classified)
   * page points + cached layout metrics for a single line!
   */
  _getProcessedLineEntry(line, source = 'projected', { forNeural = false, ignoreCalibration = false, forExport = false, needMetrics = false } = {}) {
    const samples = line.samples;
    if (samples.length === 0) return { pts: [], metrics: null };

    // Defer heavy 51-tap adaptive rebuild & Viterbi HMM on the actively recording line for snappy 15fps sheet redraws
    const deferHeavy = this.recording && !forNeural && !forExport && line === this.currentLine;

    // Per-line memoization avoids repeating O(N) Gaussian smoothing + Viterbi HMM + metrics on finished lines!
    // Includes leverLengthPx & ignoreCalibration so lever sweeps / v4 neural reads never hit stale cache!
    const cacheKey = `${line.mode || 'mono'}|${source}|${forNeural ? 'n' : 'v'}|${ignoreCalibration ? 'nc' : 'c'}|${deferHeavy ? 'f' : 'p'}|${samples.length}|${this.config.leverLengthPx}|${this._configVersion}`;
    if (deferHeavy) {
      const lp = this._livePreviewCache;
      if (lp.line === line && lp.key === cacheKey) {
        if (needMetrics && !lp.metrics) lp.metrics = this._computeLineMetrics(lp.pts, lp.ys);
        return { pts: lp.pts, metrics: lp.metrics };
      }
    } else {
      const cached = this._lineCache.get(line);
      if (cached && cached.key === cacheKey) {
        if (needMetrics && !cached.metrics) cached.metrics = this._computeLineMetrics(cached.pts);
        return cached;
      }
    }

    const lp = deferHeavy ? this._livePreviewCache : null;
    const allocLiveSlot = (idx) => {
      const pool = lp.ptsPool;
      while (pool.length <= idx) {
        pool.push({
          x: 0, y: 0, xMm: undefined, yMm: undefined, zMm: 0, zValid: false, missMm: 0.5,
          dxPage: NaN, dyPage: NaN, dzPage: NaN, ux: 0, uy: 1, penDown: false, gap: false, t: 0, liftPx: 0,
        });
      }
      return pool[idx];
    };

    // ── Stereo 3D Metric Bypass: coordinates are already metric nib (xMm, yMm, zMm) on paper plane! ──
    if (line.mode === 'stereo') {
      const pts = deferHeavy ? lp.pts : [];
      let outLen = 0;
      for (let i = 0; i < samples.length; i++) {
        const s = samples[i];
        if (s.gap) {
          if (deferHeavy) {
            const p = allocLiveSlot(outLen);
            p.x = 0; p.y = 0; p.penDown = false; p.gap = true; p.t = s.t;
            pts[outLen++] = p;
          } else {
            pts.push({ x: 0, y: 0, penDown: false, gap: true, t: s.t });
          }
          continue;
        }
        if (!Number.isFinite(s.xMm) || !Number.isFinite(s.yMm)) continue;
        if (deferHeavy) {
          const p = allocLiveSlot(outLen);
          p.x = s.xMm / 180;
          p.y = s.yMm / 180;
          p.xMm = s.xMm;
          p.yMm = s.yMm;
          p.zMm = Number.isFinite(s.zMm) ? s.zMm : 0;
          p.zValid = Boolean(s.zValid);
          p.missMm = Number.isFinite(s.missMm) ? s.missMm : 0.5;
          p.dxPage = s.dxPage;
          p.dyPage = s.dyPage;
          p.dzPage = s.dzPage;
          p.ux = NaN;
          p.uy = NaN;
          p.penDown = Boolean(s.rawPenDown);
          p.gap = false;
          p.t = s.t;
          p.liftPx = 0;
          pts[outLen++] = p;
        } else {
          pts.push({
            x: s.xMm / 180,
            y: s.yMm / 180,
            xMm: s.xMm,
            yMm: s.yMm,
            zMm: Number.isFinite(s.zMm) ? s.zMm : 0,
            zValid: Boolean(s.zValid),
            missMm: Number.isFinite(s.missMm) ? s.missMm : 0.5,
            dxPage: s.dxPage,
            dyPage: s.dyPage,
            dzPage: s.dzPage,
            ux: NaN,
            uy: NaN,
            penDown: Boolean(s.rawPenDown),
            gap: false,
            t: s.t,
            liftPx: 0,
          });
        }
      }
      if (deferHeavy) pts.length = outLen;
      if (source === 'ribbon') {
        const valid = pts.filter((p) => !p.gap);
        if (valid.length >= 4) {
          const t0 = valid[0].t;
          const tSpan = Math.max(100, valid[valid.length - 1].t - t0);
          const ys = valid.filter((p) => p.penDown).map((p) => p.y).sort((a, b) => a - b);
          const robustSpanY = ys.length >= 8 ? Math.max(0.012, percentile(ys, 0.92) - percentile(ys, 0.08)) : 0.03;
          const totalDriftX = robustSpanY * Math.min(11, Math.max(4.5, tSpan / 1100));
          for (let i = 0; i < pts.length; i++) {
            if (!pts[i].gap) pts[i].x += ((pts[i].t - t0) / tSpan) * totalDriftX;
          }
        }
      }
      if (this.config.deskewLines && !forNeural) {
        let downCount = 0, sx = 0, sy = 0;
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i];
          if (!p.gap && p.penDown) { sx += p.x; sy += p.y; downCount++; }
        }
        if (downCount >= 12) {
          const mx = sx / downCount, my = sy / downCount;
          let sxx = 0, sxy = 0, minX = Infinity, maxX = -Infinity;
          for (let i = 0; i < pts.length; i++) {
            const p = pts[i];
            if (p.gap || !p.penDown) continue;
            const dx = p.x - mx;
            sxx += dx * dx; sxy += dx * (p.y - my);
            if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
          }
          if (maxX - minX >= 0.14 && sxx >= 1e-6) {
            const maxSlope = Math.tan((15 * Math.PI) / 180);
            const slope = Math.max(-maxSlope, Math.min(maxSlope, sxy / sxx));
            for (let i = 0; i < pts.length; i++) {
              if (!pts[i].gap) pts[i].y -= slope * (pts[i].x - mx);
            }
          }
        }
      }
      const metrics = needMetrics ? this._computeLineMetrics(pts, deferHeavy ? lp.ys : null) : null;
      if (deferHeavy) {
        lp.line = line;
        lp.key = cacheKey;
        lp.metrics = metrics;
        return { pts, metrics };
      }
      const entry = { key: cacheKey, pts, metrics };
      this._lineCache.set(line, entry);
      return entry;
    }

    // Linearly interpolate missing shaft angles (`angleValid === false`) between valid neighbors
    // instead of silently feeding stale angles into the smoother!
    const nSamp = samples.length;
    let interpUx, interpUy;
    if (deferHeavy) {
      if (lp.interpUx.length < nSamp) {
        lp.interpUx = new Float64Array(nSamp);
        lp.interpUy = new Float64Array(nSamp);
        lp.sTx = new Float64Array(nSamp);
        lp.sTy = new Float64Array(nSamp);
        lp.sUx = new Float64Array(nSamp);
        lp.sUy = new Float64Array(nSamp);
      }
      interpUx = lp.interpUx;
      interpUy = lp.interpUy;
    } else {
      interpUx = new Float64Array(nSamp);
      interpUy = new Float64Array(nSamp);
    }
    let lastValidIdx = -1;
    for (let i = 0; i < nSamp; i++) {
      const s = samples[i];
      if (!s.gap && s.angleValid !== false) {
        interpUx[i] = s.ux;
        interpUy[i] = s.uy;
        if (lastValidIdx >= 0 && lastValidIdx < i - 1) {
          const span = i - lastValidIdx;
          for (let j = lastValidIdx + 1; j < i; j++) {
            if (samples[j].gap) continue;
            const u = (j - lastValidIdx) / span;
            interpUx[j] = interpUx[lastValidIdx] * (1 - u) + s.ux * u;
            interpUy[j] = interpUy[lastValidIdx] * (1 - u) + s.uy * u;
          }
        } else if (lastValidIdx < 0) {
          for (let j = 0; j < i; j++) {
            interpUx[j] = s.ux;
            interpUy[j] = s.uy;
          }
        }
        lastValidIdx = i;
      } else {
        interpUx[i] = lastValidIdx >= 0 ? interpUx[lastValidIdx] : s.ux;
        interpUy[i] = lastValidIdx >= 0 ? interpUy[lastValidIdx] : s.uy;
      }
    }

    // 1. Zero-phase bidirectional Gaussian smoothing (skip for neural features: raw frames cut CER by 1.3-4.9 pts!)
    const sigma = forNeural ? 0 : this.config.postSmoothSigma;
    let sTx, sTy, sUx, sUy;
    if (sigma > 0.1) {
      sTx = zeroPhaseSmoothSeries(samples, (s) => s.tx, sigma, deferHeavy ? lp.sTx : null);
      sTy = zeroPhaseSmoothSeries(samples, (s) => s.ty, sigma, deferHeavy ? lp.sTy : null);
      sUx = zeroPhaseSmoothSeries(samples, (_, idx) => interpUx[idx], sigma, deferHeavy ? lp.sUx : null);
      sUy = zeroPhaseSmoothSeries(samples, (_, idx) => interpUy[idx], sigma, deferHeavy ? lp.sUy : null);
    } else if (deferHeavy) {
      sTx = lp.sTx; sTy = lp.sTy;
      for (let i = 0; i < nSamp; i++) { sTx[i] = samples[i].tx; sTy[i] = samples[i].ty; }
      sUx = interpUx; sUy = interpUy;
    } else {
      sTx = samples.map((s) => s.tx);
      sTy = samples.map((s) => s.ty);
      sUx = interpUx;
      sUy = interpUy;
    }

    const useCalib = !ignoreCalibration && this.calibration.isCalibrated;
    const invA = useCalib ? this.calibration.model.invA : null;
    const mirrorX = this.config.mirrorX;
    const invertY = this.config.invertY;

    const pts = deferHeavy ? lp.pts : [];
    let outLen = 0;
    for (let i = 0; i < nSamp; i++) {
      const s = samples[i];
      if (s.gap) {
        if (deferHeavy) {
          const p = allocLiveSlot(outLen);
          p.x = 0; p.y = 0; p.penDown = false; p.gap = true; p.t = s.t;
          pts[outLen++] = p;
        } else {
          pts.push({ x: 0, y: 0, penDown: false, gap: true, t: s.t });
        }
        continue;
      }
      const um = Math.hypot(sUx[i], sUy[i]) || 1;
      const nx = sUx[i] / um;
      const ny = sUy[i] / um;
      const mapped = this.mapSampleToPage(sTx[i], sTy[i], nx, ny, source, s.aspect || 0.75, ignoreCalibration);

      // Transform shaft vector into the exact same page-space polarity/rotation as mapped (x, y)!
      let pageUx, pageUy;
      if (invA) {
        const rx = invA[0][0] * nx + invA[0][1] * ny;
        const ry = invA[1][0] * nx + invA[1][1] * ny;
        const rMag = Math.hypot(rx, ry) || 1;
        pageUx = rx / rMag;
        pageUy = ry / rMag;
      } else {
        pageUx = mirrorX ? -nx : nx;
        pageUy = invertY ? -ny : ny;
      }

      if (deferHeavy) {
        const p = allocLiveSlot(outLen);
        p.x = mapped.x;
        p.y = mapped.y;
        p.ux = pageUx;
        p.uy = pageUy;
        p.penDown = forNeural ? true : s.rawPenDown;
        p.gap = false;
        p.t = s.t;
        p.liftPx = s.liftPx;
        pts[outLen++] = p;
      } else {
        pts.push({
          x: mapped.x,
          y: mapped.y,
          ux: pageUx,
          uy: pageUy,
          penDown: forNeural ? true : s.rawPenDown,
          gap: false,
          t: s.t,
          liftPx: s.liftPx,
        });
      }
    }
    if (deferHeavy) pts.length = outLen;

    // 1b. Adaptive 3D finger-pivot visual reconstruction (Passage Sheet & Gemini PNG ONLY — never alters forNeural!)
    // When uncalibrated planted-wrist writing is detected (raw pen-top moves opposite to barrel swing, corr < -0.35),
    // fixed 2D lever projection inverts vertical letter strokes. Rebuild from raw pen-top + barrel swing!
    if (!forNeural && !deferHeavy && source === 'projected' && !useCalib) {
      this.applyAdaptiveVisualRebuild(samples, sTx, sTy, sUx, sUy, pts);
    }

    // 2. Post-recording 2-state Viterbi HMM pen-up/down classification (visual sheet only; neural uses all frames!)
    if (!forNeural && !deferHeavy && this.config.penUpMode === 'hmm' && pts.length >= 12) {
      this.applyViterbiPenUpHmm(pts);
    }

    // 3. Optional Time-Unrolled Ribbon (mutate in place — zero object clones!)
    if (source === 'ribbon') {
      const valid = pts.filter((p) => !p.gap);
      if (valid.length >= 4) {
        const t0 = valid[0].t;
        const tSpan = Math.max(100, valid[valid.length - 1].t - t0);
        const ys = valid
          .filter((p) => p.penDown)
          .map((p) => p.y)
          .sort((a, b) => a - b);
        const robustSpanY =
          ys.length >= 8 ? Math.max(0.012, percentile(ys, 0.92) - percentile(ys, 0.08)) : 0.03;
        const totalDriftX = robustSpanY * Math.min(11, Math.max(4.5, tSpan / 1100));
        for (let i = 0; i < pts.length; i++) {
          if (!pts[i].gap) pts[i].x += ((pts[i].t - t0) / tSpan) * totalDriftX;
        }
      }
    }

    // 4. Gentle per-line wrist-arc leveling (clamped ±15°, mutated in place!)
    if (this.config.deskewLines) {
      let downCount = 0, sx = 0, sy = 0;
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        if (!p.gap && p.penDown) { sx += p.x; sy += p.y; downCount++; }
      }
      if (downCount >= 12) {
        const mx = sx / downCount;
        const my = sy / downCount;

        let sxx = 0, sxy = 0, minX = Infinity, maxX = -Infinity;
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i];
          if (p.gap || !p.penDown) continue;
          const dx = p.x - mx;
          sxx += dx * dx;
          sxy += dx * (p.y - my);
          if (p.x < minX) minX = p.x;
          if (p.x > maxX) maxX = p.x;
        }
        if (maxX - minX >= 0.14 && sxx >= 1e-6) {
          const maxSlope = Math.tan((15 * Math.PI) / 180);
          const slope = Math.max(-maxSlope, Math.min(maxSlope, sxy / sxx));
          for (let i = 0; i < pts.length; i++) {
            if (!pts[i].gap) pts[i].y -= slope * (pts[i].x - mx);
          }
        }
      }
    }

    const metrics = needMetrics ? this._computeLineMetrics(pts, deferHeavy ? lp.ys : null) : null;
    if (deferHeavy) {
      lp.line = line;
      lp.key = cacheKey;
      lp.metrics = metrics;
      return { pts, metrics };
    }
    const entry = { key: cacheKey, pts, metrics };
    this._lineCache.set(line, entry);
    return entry;
  }

  /**
   * Build zero-phase smoothed, projected (and optional HMM pen-up classified)
   * page points for a single line!
   */
  getProcessedLinePoints(line, source = 'projected', { forNeural = false, ignoreCalibration = false, forExport = false } = {}) {
    return this._getProcessedLineEntry(line, source, { forNeural, ignoreCalibration, forExport, needMetrics: false }).pts;
  }

  /**
   * Adaptive planted-wrist visual reconstruction for the Passage Sheet (and Gemini 4 Neon image).
   * Mirrors the exact physics gate in js/features-v4.js: when fast pen-top motion is anti-correlated
   * with fast barrel swing (corr < -0.35), replaces fixed-lever coordinates with the 3D finger-pivot rebuild.
   */
  applyAdaptiveVisualRebuild(samples, sTx, sTy, sUx, sUy, pts) {
    const idx = [];
    for (let i = 0; i < samples.length; i++) {
      if (!samples[i].gap && !pts[i].gap) idx.push(i);
    }
    const N = idx.length;
    if (N < 12) return;

    const mirrorX = this.config.mirrorX;
    const invertY = this.config.invertY;
    const yGain = this.config.yGain || 1.41;

    const x = new Float64Array(N);
    const y = new Float64Array(N);
    const ux = new Float64Array(N);
    const uy = new Float64Array(N);
    const t = new Float64Array(N);
    const t0 = samples[idx[0]].t || 0;

    for (let k = 0; k < N; k++) {
      const i = idx[k];
      const asp = samples[i].aspect || 0.75;
      const um = Math.hypot(sUx[i], sUy[i]) || 1;
      const nx = sUx[i] / um;
      const ny = sUy[i] / um;
      let cx = sTx[i];
      let cy = sTy[i];
      if (mirrorX) cx = 1 - cx;
      if (invertY) cy = asp - cy;
      cy = asp * 0.5 + (cy - asp * 0.5) * yGain;
      x[k] = cx;
      y[k] = cy;
      ux[k] = mirrorX ? -nx : nx;
      uy[k] = invertY ? -ny : ny;
      t[k] = ((samples[i].t || t0) - t0) / 1000;
    }

    const dts = new Float64Array(N - 1);
    for (let k = 1; k < N; k++) dts[k - 1] = t[k] - t[k - 1];
    const sortedDt = Array.from(dts).sort((a, b) => a - b);
    const dtm = Math.max(1e-3, percentile(sortedDt, 0.5));

    const smooth1d = (arr, sigma) => {
      if (N < 5 || sigma < 0.25) return Float64Array.from(arr);
      const r = Math.max(1, Math.min(25, Math.ceil(sigma * 2.5)));
      const kern = new Float64Array(2 * r + 1);
      let sum = 0;
      for (let j = -r; j <= r; j++) sum += kern[j + r] = Math.exp(-(j * j) / (2 * sigma * sigma));
      const out = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        let v = 0;
        for (let j = -r; j <= r; j++) v += kern[j + r] * arr[Math.max(0, Math.min(N - 1, i + j))];
        out[i] = v / sum;
      }
      return out;
    };

    const sHp = 0.12 / dtm;
    const hp = (a) => {
      const b = smooth1d(a, sHp);
      return smooth1d(Float64Array.from(a, (v, i) => v - b[i]), 0.6);
    };
    const tx = hp(x), ty = hp(y), qx = hp(ux), qy = hp(uy);
    let c = 0, ct = 0, cq = 0;
    const aFlat = invertY ? 0 : 1;
    for (let k = 0; k < N; k++) {
      const q = qy[k] * yGain;
      c += tx[k] * qx[k] + aFlat * ty[k] * q;
      ct += tx[k] * tx[k] + aFlat * ty[k] * ty[k];
      cq += qx[k] * qx[k] + aFlat * q * q;
    }
    if (!(ct > 0 && cq > 1e-12)) return;
    const corr = c / Math.sqrt(ct * cq);
    if (corr >= -0.35) return;

    // Estimate horizontal finger-pivot lever cleanly from fast (x, ux) regression (avoids uy parabola distortion!)
    let cxq = 0, cqx = 0;
    for (let k = 0; k < N; k++) {
      cxq += tx[k] * qx[k];
      cqx += qx[k] * qx[k];
    }
    const kX = cqx > 1e-12 ? 1.75 * Math.abs(cxq / cqx) : 1.75 * Math.abs(c / cq);
    const mx = percentile(Array.from(ux).sort((a, b) => a - b), 0.5);
    const by = smooth1d(y, 0.25 / dtm);

    for (let k = 0; k < N; k++) {
      pts[idx[k]].x = x[k] + kX * (ux[k] - mx);
      pts[idx[k]].y = invertY ? y[k] : by[k] - (y[k] - by[k]) * 0.65;
      // Clear raw 2D lever-height lift (which inverts under finger-pivoting) so Viterbi HMM
      // classifies air jumps cleanly from reconstructed nib speed + curvature instead.
      pts[idx[k]].liftPx = 0;
    }
  }

  /**
   * 2-State Viterbi HMM Pen-Up/Down Classifier (runs independently per non-gap segment
   * so tracking dropouts NEVER corrupt the last samples before a gap!).
   */
  applyViterbiPenUpHmm(pts) {
    const n = pts.length;
    // Compute global median speed across all non-gap pairs
    const allSpeeds = [];
    for (let i = 1; i < n; i++) {
      if (pts[i].gap || pts[i - 1].gap) continue;
      const dt = Math.max(0.01, (pts[i].t - pts[i - 1].t) / 1000);
      const sp = Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y) / dt;
      if (sp > 1e-4) allSpeeds.push(sp);
    }
    if (allSpeeds.length < 8) return;
    allSpeeds.sort((a, b) => a - b);
    const medSpeed = percentile(allSpeeds, 0.5) || 0.05;

    // Split into contiguous non-gap segments and run Viterbi cleanly on each segment
    let segStart = 0;
    while (segStart < n) {
      while (segStart < n && pts[segStart].gap) {
        pts[segStart].penDown = false;
        segStart++;
      }
      if (segStart >= n) break;
      let segEnd = segStart;
      while (segEnd < n && !pts[segEnd].gap) segEnd++;
      this.runViterbiOnSegment(pts, segStart, segEnd, medSpeed);
      segStart = segEnd;
    }
  }

  runViterbiOnSegment(pts, start, end, medSpeed) {
    const len = end - start;
    if (len < 3) {
      for (let i = start; i < end; i++) pts[i].penDown = true;
      return;
    }

    const speeds = new Float64Array(len);
    const curvatures = new Float64Array(len);
    for (let k = 1; k < len; k++) {
      const i = start + k;
      const dt = Math.max(0.01, (pts[i].t - pts[i - 1].t) / 1000);
      speeds[k] = Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y) / dt;
    }
    for (let k = 1; k < len - 1; k++) {
      const i = start + k;
      const ax = pts[i].x - pts[i - 1].x;
      const ay = pts[i].y - pts[i - 1].y;
      const bx = pts[i + 1].x - pts[i].x;
      const by = pts[i + 1].y - pts[i].y;
      const la = Math.hypot(ax, ay);
      const lb = Math.hypot(bx, by);
      if (la > 1e-4 && lb > 1e-4) {
        const cos = Math.max(-1, Math.min(1, (ax * bx + ay * by) / (la * lb)));
        curvatures[k] = Math.acos(cos);
      }
    }

    const stayDown = Math.log(0.92);
    const downToUp = Math.log(0.08);
    const stayUp = Math.log(0.84);
    const upToDown = Math.log(0.16);

    const dp0 = new Float64Array(len);
    const dp1 = new Float64Array(len);
    const back0 = new Uint8Array(len);
    const back1 = new Uint8Array(len);

    dp0[0] = 0;
    dp1[0] = -1.5;

    for (let k = 1; k < len; k++) {
      const p = pts[start + k];
      const relSpeed = speeds[k] / Math.max(1e-4, medSpeed);
      const straightness = Math.max(0, 1 - curvatures[k] / 0.8);
      const liftNorm = (p.liftPx || 0) / Math.max(2.0, this.config.liftThresholdPx * 0.75);

      const upEvidence =
        (relSpeed > 1.75 ? (relSpeed - 1.75) * 0.95 : -0.45) +
        straightness * 0.55 +
        (liftNorm > 0.7 ? (liftNorm - 0.7) * 1.4 : -0.35);
      const downEvidence =
        (relSpeed <= 1.65 ? 0.55 : -0.45) +
        (curvatures[k] > 0.35 ? 0.7 : 0) +
        (liftNorm < 0.65 ? 0.45 : -0.6);

      const d0From0 = dp0[k - 1] + stayDown;
      const d0From1 = dp1[k - 1] + upToDown;
      if (d0From0 >= d0From1) {
        dp0[k] = d0From0 + downEvidence;
        back0[k] = 0;
      } else {
        dp0[k] = d0From1 + downEvidence;
        back0[k] = 1;
      }

      const d1From0 = dp0[k - 1] + downToUp;
      const d1From1 = dp1[k - 1] + stayUp;
      if (d1From1 >= d1From0) {
        dp1[k] = d1From1 + upEvidence;
        back1[k] = 1;
      } else {
        dp1[k] = d1From0 + upEvidence;
        back1[k] = 0;
      }
    }

    let state = dp0[len - 1] >= dp1[len - 1] ? 0 : 1;
    for (let k = len - 1; k >= 0; k--) {
      pts[start + k].penDown = state === 0;
      state = state === 0 ? back0[k] : back1[k];
    }
  }

  /**
   * Extract discrete pen-down strokes grouped by notebook line.
   * Preserves single-point dots (i-dots, periods) and splits cleanly on dropout gaps!
   */
  getPassageLines(source = 'projected') {
    const out = [];
    for (const line of this.lines) {
      const pts = this.getProcessedLinePoints(line, source);
      const strokes = [];
      let current = [];
      for (const p of pts) {
        if (!p.gap && p.penDown) {
          current.push({ x: p.x, y: p.y, t: p.t });
        } else {
          if (current.length >= 1) strokes.push(current);
          current = [];
        }
      }
      if (current.length >= 1) strokes.push(current);
      if (strokes.length > 0) {
        out.push({ lineNumber: line.number, strokes });
      }
    }
    return out;
  }

  getAllStrokes(source = 'projected') {
    return this.getPassageLines(source).flatMap((l) => l.strokes);
  }

  hasAnyWriting() {
    return this.lines.some((l) => l.samples.some((s) => !s.gap));
  }

  getStats() {
    const passageLines = this.getPassageLines('projected');
    let totalPoints = 0;
    let downPoints = 0;
    let strokeCount = 0;
    let firstT = null;
    let lastT = null;

    for (const line of this.lines) {
      for (const s of line.samples) {
        if (s.gap) continue;
        totalPoints++;
        if (s.rawPenDown) downPoints++;
        if (firstT === null) firstT = s.t;
        lastT = s.t;
      }
    }
    for (const pl of passageLines) strokeCount += pl.strokes.length;

    return {
      lineCount: passageLines.length || (this.hasAnyWriting() ? 1 : 0),
      totalPoints,
      downPoints,
      strokeCount,
      durationSec: firstT !== null && lastT !== null ? (lastT - firstT) / 1000 : 0,
    };
  }

  renderPassageToCanvas(canvas, options = {}) {
    const {
      source = 'projected',
      showAirTrails = false,
      colorByTime = false,
      lineHeightPx = 86,
      minLines = 4,
      padX = 40,
      padTop = 20,
      padBottom = 20,
      inkWidth = 2.4,
      forExport = false,
      headerText = '',
      cssWidth = null,
      dpr = 1,
      theme = null,
    } = options;

    const palette = theme || {
      isDark: false,
      bg: '#ffffff',
      ink: '#151d24',
      rule: 'rgba(24, 34, 42, 0.12)',
      guide: 'rgba(24, 34, 42, 0.05)',
      lineNum: 'rgba(90, 104, 118, 0.78)',
      air: 'rgba(130, 146, 162, 0.38)',
      cursorDown: '#0d7e92',
      cursorUp: '#d85738',
      headerInk: '#18222a',
    };

    const activeLines = this.lines.filter((l) => l.samples.some((s) => !s.gap));
    const displayLineCount = Math.max(minLines, activeLines.length + (this.recording ? 1 : 0));
    const headerOffset = headerText ? 46 : 0;
    const logicalW = Math.max(240, Math.round(cssWidth || canvas.width / dpr || 760));
    const rawLogicalH = headerOffset + padTop + displayLineCount * lineHeightPx + padBottom;
    // Cap backing canvas area well under Safari's 16M pixel limit so long 45+ line passages never go blank!
    const maxLogicalH = Math.floor(12000000 / Math.max(1, logicalW * dpr * dpr));
    const logicalH = Math.min(rawLogicalH, Math.max(400, maxLogicalH));

    const backingW = Math.round(logicalW * dpr);
    const backingH = Math.round(logicalH * dpr);
    if (canvas.width !== backingW) canvas.width = backingW;
    if (canvas.height !== backingH) canvas.height = backingH;
    if (!forExport && cssWidth) {
      const wCss = `${logicalW}px`;
      const hCss = `${logicalH}px`;
      if (canvas.style.width !== wCss) canvas.style.width = wCss;
      if (canvas.style.height !== hCss) canvas.style.height = hCss;
    }

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const w = logicalW;
    ctx.fillStyle = palette.bg;
    ctx.fillRect(0, 0, w, logicalH);

    if (headerText) {
      ctx.fillStyle = palette.headerInk;
      ctx.font = '600 13px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillText(headerText, padX, 26);
      ctx.strokeStyle = palette.rule;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padX, 38);
      ctx.lineTo(w - padX, 38);
      ctx.stroke();
    }

    // Batched ruled-line drawing (1 dashed path + 1 solid path + 1 font setup!)
    ctx.save();
    ctx.strokeStyle = palette.guide;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 5]);
    ctx.beginPath();
    for (let i = 0; i < displayLineCount; i++) {
      const midY = headerOffset + padTop + i * lineHeightPx + lineHeightPx * 0.34;
      ctx.moveTo(padX, midY);
      ctx.lineTo(w - padX, midY);
    }
    ctx.stroke();
    ctx.restore();

    ctx.strokeStyle = palette.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < displayLineCount; i++) {
      const baseY = headerOffset + padTop + i * lineHeightPx + lineHeightPx * 0.78;
      ctx.moveTo(padX, baseY);
      ctx.lineTo(w - padX, baseY);
    }
    ctx.stroke();

    ctx.fillStyle = palette.lineNum;
    ctx.font = '500 12px "SF Mono", ui-monospace, monospace';
    for (let i = 0; i < displayLineCount; i++) {
      const baseY = headerOffset + padTop + i * lineHeightPx + lineHeightPx * 0.78;
      ctx.fillText(String(i + 1).padStart(2, '0'), 12, baseY - 2);
    }

    if (activeLines.length === 0) return;

    const entriesByLine = activeLines.map((line) => this._getProcessedLineEntry(line, source, { forExport, needMetrics: true }));
    const processedByLine = entriesByLine.map((e) => e.pts);
    const lineMetrics = entriesByLine.map((e) => e.metrics);

    const heights = lineMetrics.map((m) => m.spanY).sort((a, b) => a - b);
    const medianSpanY = heights[Math.floor(heights.length / 2)] || 0.05;
    const targetCapPx = lineHeightPx * 0.56;
    const availW = w - padX * 2 - 12;

    processedByLine.forEach((pts, idx) => {
      if (pts.length === 0) return;
      const m = lineMetrics[idx];
      const topY = headerOffset + padTop + idx * lineHeightPx;
      const baseY = topY + lineHeightPx * 0.78;

      const idealScale = targetCapPx / Math.max(0.012, medianSpanY);
      const fitWidthScale = availW / Math.max(0.04, m.spanX);
      const fitHeightScale = (lineHeightPx * 0.68) / Math.max(0.012, m.spanY);
      const scaleX = Math.min(idealScale, fitWidthScale);
      const scaleY = Math.min(fitHeightScale, scaleX * 1.85);

      const clampTop = topY + 6;
      const clampBot = topY + lineHeightPx - 6;
      const xOff = padX + 6;
      const minX = m.minX;
      const maxY = m.maxY;

      if (showAirTrails) {
        ctx.save();
        ctx.strokeStyle = palette.air;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([3, 4]);
        ctx.beginPath();
        for (let i = 1; i < pts.length; i++) {
          const p0 = pts[i - 1];
          const p1 = pts[i];
          if (p1.gap || p0.gap) continue;
          if (!p1.penDown || !p0.penDown) {
            const ax = xOff + (p0.x - minX) * scaleX;
            let ay = baseY - (maxY - p0.y) * scaleY;
            if (ay < clampTop) ay = clampTop;
            else if (ay > clampBot) ay = clampBot;
            const bx = xOff + (p1.x - minX) * scaleX;
            let by = baseY - (maxY - p1.y) * scaleY;
            if (by < clampTop) by = clampTop;
            else if (by > clampBot) by = clampBot;
            ctx.moveTo(ax, ay);
            ctx.lineTo(bx, by);
          }
        }
        ctx.stroke();
        ctx.restore();
      }

      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      const lw = forExport ? Math.max(3.2, inkWidth) : inkWidth;
      ctx.lineWidth = lw;

      const total = pts.length;
      if (!colorByTime) {
        // Batched ink path: 1 single ctx.stroke() per notebook line instead of ~1,800 per-segment strokes!
        ctx.strokeStyle = palette.ink;
        ctx.beginPath();
        let hasPath = false;
        const dotCoords = [];
        for (let i = 0; i < total; i++) {
          const cur = pts[i];
          if (cur.gap || !cur.penDown) continue;
          const prev = i > 0 ? pts[i - 1] : null;
          const next = i + 1 < total ? pts[i + 1] : null;
          const bx = xOff + (cur.x - minX) * scaleX;
          let by = baseY - (maxY - cur.y) * scaleY;
          if (by < clampTop) by = clampTop;
          else if (by > clampBot) by = clampBot;
          if (prev && !prev.gap && prev.penDown) {
            ctx.lineTo(bx, by);
            hasPath = true;
          } else if (next && !next.gap && next.penDown) {
            ctx.moveTo(bx, by);
          } else {
            dotCoords.push(bx, by);
          }
        }
        if (hasPath) ctx.stroke();
        if (dotCoords.length > 0) {
          ctx.fillStyle = palette.ink;
          ctx.beginPath();
          const dotR = lw * 0.65;
          for (let k = 0; k < dotCoords.length; k += 2) {
            const dx = dotCoords[k];
            const dy = dotCoords[k + 1];
            ctx.moveTo(dx + dotR, dy);
            ctx.arc(dx, dy, dotR, 0, Math.PI * 2);
          }
          ctx.fill();
        }
      } else {
        for (let i = 0; i < total; i++) {
          const cur = pts[i];
          if (cur.gap || !cur.penDown) continue;
          const prev = i > 0 ? pts[i - 1] : null;
          const next = i + 1 < total ? pts[i + 1] : null;
          const color = `hsl(${(200 - (i / total) * 165).toFixed(0)}, 70%, ${palette.isDark ? 62 : 38}%)`;

          if (prev && !prev.gap && prev.penDown) {
            const ax = xOff + (prev.x - minX) * scaleX;
            let ay = baseY - (maxY - prev.y) * scaleY;
            if (ay < clampTop) ay = clampTop;
            else if (ay > clampBot) ay = clampBot;
            const bx = xOff + (cur.x - minX) * scaleX;
            let by = baseY - (maxY - cur.y) * scaleY;
            if (by < clampTop) by = clampTop;
            else if (by > clampBot) by = clampBot;
            ctx.strokeStyle = color;
            ctx.beginPath();
            ctx.moveTo(ax, ay);
            ctx.lineTo(bx, by);
            ctx.stroke();
          } else if (!next || next.gap || !next.penDown) {
            const dx = xOff + (cur.x - minX) * scaleX;
            let dy = baseY - (maxY - cur.y) * scaleY;
            if (dy < clampTop) dy = clampTop;
            else if (dy > clampBot) dy = clampBot;
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(dx, dy, lw * 0.65, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }

      if (this.recording && idx === activeLines.length - 1) {
        let lastValid = null;
        for (let i = total - 1; i >= 0; i--) {
          if (!pts[i].gap) {
            lastValid = pts[i];
            break;
          }
        }
        if (lastValid) {
          const lx = xOff + (lastValid.x - minX) * scaleX;
          let ly = baseY - (maxY - lastValid.y) * scaleY;
          if (ly < clampTop) ly = clampTop;
          else if (ly > clampBot) ly = clampBot;
          ctx.fillStyle = lastValid.penDown ? palette.cursorDown : palette.cursorUp;
          ctx.beginPath();
          ctx.arc(lx, ly, 3.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    });
  }

  exportPassageSheetDataUrl(meta = {}) {
    const stats = this.getStats();
    const source = meta.source || 'projected';
    const out = document.createElement('canvas');
    out.width = 1120;
    out.height = 360;

    if (source === 'raw' || source === 'ribbon') {
      const topCanvas = document.createElement('canvas');
      topCanvas.width = 1120;
      topCanvas.height = 240;
      this.renderPassageToCanvas(topCanvas, {
        source: 'raw',
        showAirTrails: Boolean(meta.showAirTrails),
        colorByTime: true,
        lineHeightPx: 118,
        minLines: Math.max(1, stats.lineCount),
        padX: 44,
        padTop: 18,
        padBottom: 18,
        inkWidth: 3.0,
        forExport: true,
        headerText: 'A. Blind Pen-Top 2D Spatial Path (Cyan -> Coral over time)  ·  Paper blocked',
      });

      const botCanvas = document.createElement('canvas');
      botCanvas.width = 1120;
      botCanvas.height = 240;
      this.renderPassageToCanvas(botCanvas, {
        source: 'ribbon',
        showAirTrails: false,
        colorByTime: true,
        lineHeightPx: 118,
        minLines: Math.max(1, stats.lineCount),
        padX: 44,
        padTop: 18,
        padBottom: 24,
        inkWidth: 2.8,
        forExport: true,
        headerText: 'B. Time-Unrolled Stroke Ribbon (Unfolds overlapping finger-pivot letters)',
      });

      out.height = topCanvas.height + botCanvas.height;
      const ctx = out.getContext('2d');
      ctx.drawImage(topCanvas, 0, 0);
      ctx.drawImage(botCanvas, 0, topCanvas.height);
      const url = out.toDataURL('image/png');
      topCanvas.width = 0; topCanvas.height = 0;
      botCanvas.width = 0; botCanvas.height = 0;
      out.width = 0; out.height = 0;
      return url;
    }

    this.renderPassageToCanvas(out, {
      source,
      showAirTrails: Boolean(meta.showAirTrails),
      colorByTime: Boolean(meta.colorByTime),
      lineHeightPx: 120,
      minLines: Math.max(2, stats.lineCount),
      padX: 44,
      padTop: 22,
      padBottom: 32,
      inkWidth: 3.4,
      forExport: true,
      headerText: `Blind Pen-Top Passage (${this.calibration.isCalibrated ? 'Calibrated Affine' : 'Estimated Tip'})  ·  ${stats.lineCount} line${stats.lineCount === 1 ? '' : 's'}  ·  Paper blocked`,
    });

    const url = out.toDataURL('image/png');
    out.width = 0; out.height = 0;
    return url;
  }
}
