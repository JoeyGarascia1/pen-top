#!/usr/bin/env node
/**
 * Synthetic 3D Ground-Truth Verification Harness for `js/stereo-engine.js` & `js/pen-pose-tracker.js`
 *
 * Simulates a MacBook FaceTime HD (30 fps) + USB-C iPhone Continuity Camera (60 fps)
 * at 65° azimuth observing a plain 140 mm pen writing on a FLAT desk with:
 *   - 37 ms asynchronous transport lag (Cam 2 lags Cam 1) + negative -45 ms live check
 *   - 6 px click-height mismatch along Cam 2's barrel
 *   - 0.65 px cap noise & 0.25° barrel angle noise on both cameras
 *   - 2.0 mm vertical pen lifts (planted-wrist finger pivoting!)
 *   - 10-frame Cam 2 occlusion fallback test (RTS two-sided bridging)
 *   - 2° camera bump watchdog test (raw epipolar d_miss independent of IEKF)
 *   - Gate 8: CMOS rolling-shutter 18 ms / 8 ms 9-DOF BA + row-timing + barrel de-skew
 *   - Gate 9: Epipolar 1D re-lock probe accuracy (< 3 px) + PenPoseTracker 1-frame full-frame re-lock
 */

import {
  StereoCalibrator,
  StereoReconstructor,
  computeFundamentalMatrix,
  makeIntrinsics,
  add3,
  sub3,
  scale3,
  dot3,
  cross3,
  normalize3,
  mul3x3,
  mul3x3Vec,
  transpose3,
  rodrigues,
  projectPoint,
} from './stereo-engine.js';
import { PenPoseTracker } from './pen-pose-tracker.js';

const DEG = Math.PI / 180;

// Deterministic Gaussian PRNG (Box-Muller); pass `--seed=<N>` or `--multi-seed` (20 seeds) via CLI.
const cliArgs = process.argv.slice(2);
const multiSeedMode = cliArgs.includes('--multi-seed') || cliArgs.some((a) => a.startsWith('--range='));
const seedArg = cliArgs.find((a) => a.startsWith('--seed='));
const rangeArg = cliArgs.find((a) => a.startsWith('--range='))?.slice(8).split('-').map(Number); // --range=5001-5060
const SEEDS_TO_RUN = rangeArg
  ? Array.from({ length: rangeArg[1] - rangeArg[0] + 1 }, (_, i) => rangeArg[0] + i)
  : multiSeedMode
  ? [20261224, 1, 2, 3, 4, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 42, 77, 99, 1234, 9999]
  : [seedArg ? Number(seedArg.slice('--seed='.length)) || 20261224 : 20261224];

let rngS = 20261224;
function resetRng(seed) {
  rngS = (seed >>> 0) || 1;
}
function randU() {
  rngS = (Math.imul(1664525, rngS) + 1013904223) >>> 0;
  return (rngS + 0.5) / 4294967296;
}
function randN(std = 1) {
  return std * Math.sqrt(-2 * Math.log(randU())) * Math.cos(2 * Math.PI * randU());
}

/** Build a look-at camera rotation matrix R_worldToCam (+X right, +Y down, +Z forward) from eye -> target. */
function lookAt(eye, target, upHint = [0, 0, 1]) {
  const zAxis = normalize3(sub3(target, eye));
  const xAxis = normalize3(cross3(zAxis, upHint));
  const yAxis = normalize3(cross3(zAxis, xAxis)); // points down in CV coords when upHint = +Z
  return [xAxis, yAxis, zAxis];
}

// ─── World Setup (metric mm, desk = plane Z = 0, +X right, +Y page-down, +Z up) ─

const DESK_CENTER = [0, 0, 0];
const PEN_LOOK = [0, 0, 60]; // cameras aimed above paper at upper pen barrel

// Cam 1 (MacBook) facing writer across the desk at 32° elevation, 410 mm away
const az1 = 0 * DEG, el1 = 32 * DEG, dist1 = 410;
const eye1 = [dist1 * Math.cos(el1) * Math.sin(az1), -dist1 * Math.cos(el1) * Math.cos(az1), dist1 * Math.sin(el1)];
const Rw1 = lookAt(eye1, PEN_LOOK, [0, 0, 1]);

// Cam 2 (iPhone) at 65° azimuth to front-left, 28° elevation, 390 mm away
const az2 = -65 * DEG, el2 = 28 * DEG, dist2 = 390;
const eye2 = [dist2 * Math.cos(el2) * Math.sin(az2), -dist2 * Math.cos(el2) * Math.cos(az2), dist2 * Math.sin(el2)];
const Rw2 = lookAt(eye2, PEN_LOOK, [0, 0, 1]);

const TRUE_BASELINE_MM = Math.hypot(eye2[0] - eye1[0], eye2[1] - eye1[1], eye2[2] - eye1[2]);
const TRUE_L_MM = 140.0;
const TRUE_DT0_MS = 37.0;      // Cam 2 timestamps lag Cam 1 by +37 ms
const TRUE_CLICK_SHIFT_2 = 6.0; // User clicked 6 px LOWER down Cam 2's barrel (so du2Px should recover ~ -6.0)

const cam1 = makeIntrinsics(1280, 720, 0.785);
const cam2 = makeIntrinsics(1280, 720, 0.701);

/** Project a world 3D point (mm) into camera (eye, Rw, intrinsics). */
function projectWorld(cam, eye, Rw, P) {
  const pc = mul3x3Vec(Rw, sub3(P, eye));
  return projectPoint(cam, pc);
}

/** Synthesize a single camera frame observation of pen (T_mm, d_hat_down) with realistic pixel & angle noise. */
function observePen(cam, eye, Rw, T, dDown, tMs, { clickShiftPx = 0, posNoisePx = 0.65, angNoiseDeg = 0.25 } = {}) {
  const pCap = projectWorld(cam, eye, Rw, T);
  const pMid = projectWorld(cam, eye, Rw, add3(T, scale3(dDown, 55.0)));
  if (!pCap || !pMid) return { t: tMs, x: 0, y: 0, ux: 0, uy: 1, valid: false, confidence: 0 };
  const dx = pMid[0] - pCap[0], dy = pMid[1] - pCap[1];
  const th = Math.atan2(dx, dy) + randN(angNoiseDeg * DEG);
  const ux = Math.sin(th), uy = Math.cos(th);
  const x = pCap[0] + clickShiftPx * ux + randN(posNoisePx);
  const y = pCap[1] + clickShiftPx * uy + randN(posNoisePx);
  return { t: tMs, x, y, ux, uy, valid: true, confidence: 95 };
}

/** Sample a continuous 3D pen trajectory `poseFn(tSec) -> { T, dDown }` asynchronously on Cam 1 (30 fps) & Cam 2 (60 fps). */
function captureDualStreams(durSec, poseFn, { Rw2Override = Rw2, posNoise = 0.65, angNoise = 0.25 } = {}) {
  const s1 = [], s2 = [];
  const dt1 = 1000 / 30, dt2 = 1000 / 60;
  for (let tMs = 0; tMs <= durSec * 1000; tMs += dt1) {
    const tj = tMs + randN(0.6); // realistic rVFC jitter
    const { T, dDown } = poseFn(tj / 1000);
    s1.push(observePen(cam1, eye1, Rw1, T, dDown, tj, { clickShiftPx: 0, posNoisePx: posNoise, angNoiseDeg: angNoise }));
  }
  for (let tMs = 0; tMs <= durSec * 1000; tMs += dt2) {
    const tj = tMs + randN(0.4);
    const { T, dDown } = poseFn(tj / 1000);
    // Cam 2 reports timestamp shifted by +TRUE_DT0_MS!
    s2.push(observePen(cam2, eye2, Rw2Override, T, dDown, tj + TRUE_DT0_MS, {
      clickShiftPx: TRUE_CLICK_SHIFT_2,
      posNoisePx: posNoise,
      angNoiseDeg: angNoise,
    }));
  }
  return { s1, s2 };
}

function runSuiteForSeed(seed, quiet = false) {
  resetRng(seed);

const WAVE_SEC = 10; // as the app asks for. With 6 s only 44 of 60 seeds passed: too little data for the time offset (see docs/STEREO_3D_PLAN.md)

// ─── Step 1: 10-Second 3D Pen Wave Calibration ──────────────────────────────

const wavePose = (t) => {
  // Rich 3D Lissajous/helix waving in a ~180 x 140 x 110 mm volume above desk
  const Tx = 85 * Math.sin(1.7 * t) + 18 * Math.cos(3.1 * t);
  const Ty = 65 * Math.sin(2.3 * t + 0.6);
  const Tz = 140 + 52 * Math.cos(1.3 * t + 0.3);
  // Vary pen tilt smoothly too so du2Px is strongly observable!
  const dDown = normalize3([
    -0.20 + 0.35 * Math.sin(2.1 * t + 0.4),
    -0.30 + 0.25 * Math.cos(1.9 * t),
    -0.88,
  ]);
  return { T: [Tx, Ty, Tz], dDown };
};

const wave = captureDualStreams(WAVE_SEC, wavePose);
const calib = new StereoCalibrator({ cam1, cam2, penLengthMm: TRUE_L_MM });
const t0 = performance.now();
const ext = calib.solveExtrinsicsFromWave(wave.s1, wave.s2);
const baMs = performance.now() - t0;

// ─── Step 2: 2-Second Nib-Pinned Pivot ──────────────────────────────────────

const pivotNib = [5, -10, 0];
const pivotPose = (t) => {
  const ang = 2.0 * Math.PI * 0.85 * t;
  const tilt = 22 * DEG;
  const vUp = normalize3([
    0.15 + Math.sin(tilt) * Math.cos(ang),
    0.35 + Math.sin(tilt) * Math.sin(ang),
    Math.cos(tilt),
  ]);
  const T = add3(pivotNib, scale3(vUp, TRUE_L_MM));
  return { T, dDown: scale3(vUp, -1) };
};
const pivot = captureDualStreams(2.2, pivotPose);
const penScale = calib.solvePenLengthFromPivot(pivot.s1, pivot.s2, TRUE_L_MM);

// ─── Step 3: Horizontal + Vertical "L" Strokes on Flat Desk (Z = 0) ─────────

const strokePose = (x0, y0, x1, y1, dur) => (t) => {
  const u = Math.max(0, Math.min(1, t / dur));
  const nx = x0 + (x1 - x0) * u;
  const ny = y0 + (y1 - y0) * u;
  const vUp = normalize3([0.16 - 0.002 * nx, 0.38 - 0.002 * ny, 0.91]);
  return { T: add3([nx, ny, 0], scale3(vUp, TRUE_L_MM)), dDown: scale3(vUp, -1) };
};
const horiz = captureDualStreams(1.6, strokePose(-60, -10, 60, -10, 1.6));
const vert = captureDualStreams(1.6, strokePose(-60, -35, -60, 45, 1.6));
const plane = calib.solvePaperPlaneFromL(horiz.s1, horiz.s2, vert.s1, vert.s2);
const model = calib.getCalibrationModel();

// ─── Evaluation: Flat-Desk Planted-Wrist Writing + 2.0 mm Lifts + Occlusion ─

const smoothstep = (u) => {
  const c = Math.max(0, Math.min(1, u));
  return c * c * c * (10 + c * (-15 + 6 * c));
};

const writeDuration = 4.0;
const writeTruth = (t) => {
  // Smooth cursive strokes with realistic 2.0 mm pen-lift plateaus & 165 ms hand shifts between words
  const period = 0.8;
  const wordIdx = Math.floor(t / period);
  const segU = (t % period) / period; // 0..1 within word cycle
  // Pen lifts smoothly to 2.0 mm between segU = 0.72..0.96 (192 ms lift, 25 ms rise/fall)
  let z = 0.0;
  if (segU >= 0.72 && segU <= 0.96) {
    if (segU < 0.76) z = 2.0 * smoothstep((segU - 0.72) / 0.04);
    else if (segU > 0.92) z = 2.0 * smoothstep((0.96 - segU) / 0.04);
    else z = 2.0;
  }
  // Smooth planted-wrist anchor shifts to next word during the pen-up lift (segU 0.74..0.94, ~160 ms)
  const shiftFrac = smoothstep((segU - 0.74) / 0.20);
  const anchorX = -55 + 22.4 * (wordIdx + shiftFrac) + 11;

  const nx = -55 + 28 * t + 7 * Math.sin(2 * Math.PI * 2.5 * t);
  const ny = 9 * Math.sin(2 * Math.PI * 3.5 * t);
  // Planted-wrist finger pivoting (top moves opposite nib!)
  const vUp = normalize3([
    0.14 - (nx - anchorX) / (0.45 * TRUE_L_MM),
    0.36 - ny / (0.45 * TRUE_L_MM),
    0.90,
  ]);
  const N = [nx, ny, z];
  return { N, T: add3(N, scale3(vUp, TRUE_L_MM)), dDown: scale3(vUp, -1), penDown: z < 1.0 };
};

const writeStreams = captureDualStreams(writeDuration, writeTruth);
const recon = new StereoReconstructor(model);

// Measure post-recording offline stereo reconstruction (exact centered Catmull-Rom + 11 ms zero-phase smoothing)
const series = recon.reconstructSeries(writeStreams.s1, writeStreams.s2);
let xySq = 0, zSq = 0, nEval = 0;
let tp = 0, fp = 0, fn = 0, tn = 0;
const reconPts = [];
const truthPts = [];

for (let i = 4; i < series.length - 4; i++) {
  const out = series[i];
  const trueT = (out.t - TRUE_DT0_MS) / 1000;
  const tr = writeTruth(trueT);
  reconPts.push([out.xMm, out.yMm, out.zMm]);
  truthPts.push(tr.N);

  // Check geometric pen-up F1 (pen-up = positive class!)
  const predUp = !out.penDown;
  const trueUp = !tr.penDown;
  if (predUp && trueUp) tp++;
  else if (predUp && !trueUp) fp++;
  else if (!predUp && trueUp) fn++;
  else tn++;
}

// Align constant origin offset (p0 is centroid of L-strokes, not [0,0,0]) to measure metric XY/Z RMS error!
const meanDiff = [0, 0, 0];
for (let i = 0; i < reconPts.length; i++) {
  meanDiff[0] += reconPts[i][0] - truthPts[i][0];
  meanDiff[1] += reconPts[i][1] - truthPts[i][1];
  meanDiff[2] += reconPts[i][2] - truthPts[i][2];
}
meanDiff[0] /= reconPts.length; meanDiff[1] /= reconPts.length; meanDiff[2] /= reconPts.length;

for (let i = 0; i < reconPts.length; i++) {
  const ex = (reconPts[i][0] - meanDiff[0]) - truthPts[i][0];
  const ey = (reconPts[i][1] - meanDiff[1]) - truthPts[i][1];
  const ez = reconPts[i][2] - truthPts[i][2]; // Z has NO offset subtraction — must be true 0 mm on desk!
  xySq += ex * ex + ey * ey;
  zSq += ez * ez;
  nEval++;
}
const xyRmsMm = Math.sqrt(xySq / nEval);
const zRmsMm = Math.sqrt(zSq / nEval);
const penUpF1 = (2 * tp) / Math.max(1, 2 * tp + fp + fn);

// ─── Test 5: 10-Frame Cam 2 Occlusion Fallback Continuity (during pen-down writing) ─

const occS2 = writeStreams.s2.map((s, idx) => (idx >= 55 && idx < 65 ? { ...s, valid: false } : s));
const reconOcc = new StereoReconstructor(model);
const occSeries = reconOcc.reconstructSeries(writeStreams.s1, occS2);
let fbSq = 0, fbCount = 0;
for (const out of occSeries) {
  if (out.fallback && out._srcIdx >= 55 && out._srcIdx < 65) {
    const tr = writeTruth((out.t - TRUE_DT0_MS) / 1000);
    const ex = (out.xMm - meanDiff[0]) - tr.N[0];
    const ey = (out.yMm - meanDiff[1]) - tr.N[1];
    fbSq += ex * ex + ey * ey;
    fbCount++;
  }
}
const fbRmsMm = fbCount > 0 ? Math.sqrt(fbSq / fbCount) : Infinity;

// ─── Test 6: 2° Camera Bump Watchdog (pitch tilt — must fire within <= 15 frames) ─

const Rw2Bumped = mul3x3(rodrigues([2.0 * DEG, 0, 0]), Rw2);
const bumpStreams = captureDualStreams(1.5, writeTruth, { Rw2Override: Rw2Bumped });
const reconBump = new StereoReconstructor(model);
let bumpFiredAt = -1;
let bumpAlertSeen = false;
for (let i = 4; i < bumpStreams.s2.length - 4; i++) {
  const out = reconBump.reconstructAt(bumpStreams.s2[i].t, bumpStreams.s1, bumpStreams.s2);
  if (reconBump.bumpWarning) {
    bumpFiredAt = i - 3;
    bumpAlertSeen = Boolean(out?.bumpAlert && reconBump.bumpAlert);
    break;
  }
}

// Verify backward-compatible output contract including new `dPage` & `bumpAlert` fields + negative dt0Ms live lookahead
let dPageMaxNormErr = 0;
let contractOk = series.length > 50 && plane.zThreshMm >= 0.95;
for (let i = 4; i < series.length - 4; i++) {
  const o = series[i];
  if (
    !Number.isFinite(o.xMm) || !Number.isFinite(o.yMm) || !Number.isFinite(o.zMm) ||
    typeof o.penDown !== 'boolean' || typeof o.zValid !== 'boolean' ||
    typeof o.fallback !== 'boolean' || typeof o.bumpAlert !== 'boolean' ||
    !Array.isArray(o.d) || o.d.length !== 3 ||
    !Array.isArray(o.dPage) || o.dPage.length !== 3
  ) {
    contractOk = false;
    break;
  }
  const nErr = Math.abs(Math.hypot(o.dPage[0], o.dPage[1], o.dPage[2]) - 1);
  if (nErr > dPageMaxNormErr) dPageMaxNormErr = nErr;
}

// Negative dt0Ms (-45 ms) live reconstructLatest() regression check
const negDt0 = -45.0;
const negS1 = [], negS2 = [];
for (let tMs = 0; tMs <= 1200; tMs += 1000 / 30) {
  const { T, dDown } = writeTruth(tMs / 1000);
  negS1.push(observePen(cam1, eye1, Rw1, T, dDown, tMs, { clickShiftPx: 0 }));
}
for (let tMs = 0; tMs <= 1200; tMs += 1000 / 60) {
  const { T, dDown } = writeTruth(tMs / 1000);
  negS2.push(observePen(cam2, eye2, Rw2, T, dDown, tMs + negDt0, { clickShiftPx: TRUE_CLICK_SHIFT_2 }));
}
const reconNeg = new StereoReconstructor({ ...model, dt0Ms: negDt0 });
let negStereoOk = 0, negTotal = 0;
for (let i1 = 0, i2 = 0; i1 < negS1.length || i2 < negS2.length; ) {
  const t1 = i1 < negS1.length ? negS1[i1].t : Infinity;
  const t2 = i2 < negS2.length ? negS2[i2].t : Infinity;
  if (t1 <= t2) reconNeg.pushCam1(negS1[i1++]);
  else {
    reconNeg.pushCam2(negS2[i2++]);
    if (i2 > 8) {
      negTotal++;
      const out = reconNeg.reconstructLatest();
      if (out && out.valid && out.zValid && !out.fallback && out.dPage?.length === 3) negStereoOk++;
    }
  }
}

// ─── Test 8 (Gate 8): Rolling-Shutter 18 ms / 8 ms Row-Timing & Barrel De-Skew ─

const TRUE_TREAD1_MS = 18.0;
const TRUE_TREAD2_MS = 8.0;

/** Exact physical CMOS rolling-shutter observation (implicit row-timing solve for cap & upper shaft). */
function observePenRS(cam, eye, Rw, poseFn, tFramePhysSec, tReadMs, {
  clickShiftPx = 0, posNoisePx = 0.65, angNoiseDeg = 0.25, shaftMm = 20.0,
} = {}) {
  let tCap = tFramePhysSec;
  let pCap = null;
  for (let k = 0; k < 5; k++) {
    pCap = projectWorld(cam, eye, Rw, poseFn(tCap).T);
    if (!pCap) return { t: tFramePhysSec * 1000, x: 0, y: 0, ux: 0, uy: 1, valid: false, confidence: 0 };
    tCap = tFramePhysSec + (tReadMs / 1000) * (pCap[1] / cam.h - 0.5);
  }
  let tMid = tCap;
  let pMid = null;
  for (let k = 0; k < 5; k++) {
    const { T, dDown } = poseFn(tMid);
    pMid = projectWorld(cam, eye, Rw, add3(T, scale3(dDown, shaftMm)));
    if (!pMid) return { t: tFramePhysSec * 1000, x: 0, y: 0, ux: 0, uy: 1, valid: false, confidence: 0 };
    tMid = tFramePhysSec + (tReadMs / 1000) * (pMid[1] / cam.h - 0.5);
  }
  const th = Math.atan2(pMid[0] - pCap[0], pMid[1] - pCap[1]) + randN(angNoiseDeg * DEG);
  const ux = Math.sin(th), uy = Math.cos(th);
  return {
    t: tFramePhysSec * 1000,
    x: pCap[0] + clickShiftPx * ux + randN(posNoisePx),
    y: pCap[1] + clickShiftPx * uy + randN(posNoisePx),
    ux, uy, valid: true, confidence: 95,
  };
}

function captureDualRS(durSec, poseFn, { tRead1 = TRUE_TREAD1_MS, tRead2 = TRUE_TREAD2_MS, posNoise = 0.65, angNoise = 0.25 } = {}) {
  const s1 = [], s2 = [];
  for (let tMs = 0; tMs <= durSec * 1000; tMs += 1000 / 30) {
    const tj = tMs + randN(0.5);
    const o = observePenRS(cam1, eye1, Rw1, poseFn, tj / 1000, tRead1, { clickShiftPx: 0, posNoisePx: posNoise, angNoiseDeg: angNoise });
    o.t = tj;
    s1.push(o);
  }
  for (let tMs = 0; tMs <= durSec * 1000; tMs += 1000 / 60) {
    const tj = tMs + randN(0.3);
    const o = observePenRS(cam2, eye2, Rw2, poseFn, tj / 1000, tRead2, { clickShiftPx: TRUE_CLICK_SHIFT_2, posNoisePx: posNoise, angNoiseDeg: angNoise });
    o.t = tj + TRUE_DT0_MS;
    s2.push(o);
  }
  return { s1, s2 };
}

const wavePoseRS = (t) => ({
  T: [90 * Math.sin(2.4 * t) + 20 * Math.cos(3.7 * t), 70 * Math.sin(2.8 * t + 0.6), 140 + 65 * Math.cos(1.8 * t + 0.3)],
  dDown: normalize3([-0.20 + 0.35 * Math.sin(2.1 * t + 0.4), -0.30 + 0.25 * Math.cos(1.9 * t), -0.88]),
});
const calRS = new StereoCalibrator({ cam1, cam2, penLengthMm: TRUE_L_MM });
const waveRS = captureDualRS(WAVE_SEC, wavePoseRS);
const extRS = calRS.solveExtrinsicsFromWave(waveRS.s1, waveRS.s2);
const pivRS = captureDualRS(2.2, pivotPose);
calRS.solvePenLengthFromPivot(pivRS.s1, pivRS.s2, TRUE_L_MM);
const hRS = captureDualRS(1.6, strokePose(-60, -10, 60, -10, 1.6));
const vRS = captureDualRS(1.6, strokePose(-60, -35, -60, 45, 1.6));
calRS.solvePaperPlaneFromL(hRS.s1, hRS.s2, vRS.s1, vRS.s2);
const modelRS = calRS.getCalibrationModel();

const writeRS = captureDualRS(4.0, writeTruth);
const evalRSModel = (m) => {
  const r = new StereoReconstructor(m);
  const ser = r.reconstructSeries(writeRS.s1, writeRS.s2);
  let mx = 0, my = 0, n = 0;
  for (let i = 4; i < ser.length - 4; i++) {
    const tr = writeTruth((ser[i].t - TRUE_DT0_MS) / 1000);
    mx += ser[i].xMm - tr.N[0]; my += ser[i].yMm - tr.N[1]; n++;
  }
  mx /= n; my /= n;
  let xySqR = 0, zSqR = 0;
  for (let i = 4; i < ser.length - 4; i++) {
    const o = ser[i], tr = writeTruth((o.t - TRUE_DT0_MS) / 1000);
    xySqR += (o.xMm - mx - tr.N[0]) ** 2 + (o.yMm - my - tr.N[1]) ** 2;
    zSqR += (o.zMm - tr.N[2]) ** 2;
  }
  return { xyRms: Math.sqrt(xySqR / n), zRms: Math.sqrt(zSqR / n) };
};
const rsComp = evalRSModel(modelRS);
const rsUncomp = evalRSModel({ ...modelRS, tRead1Ms: 0, tRead2Ms: 0 });
const rsReadErr1 = Math.abs(extRS.tRead1Ms - TRUE_TREAD1_MS);
const rsReadErr2 = Math.abs(extRS.tRead2Ms - TRUE_TREAD2_MS);

// ─── Test 9 (Gate 9): Epipolar 1D Re-Lock Probe Accuracy (< 3 px) + PenPoseTracker Re-Lock ─

const Fmat = computeFundamentalMatrix(model);
const reconEpi = new StereoReconstructor(model);
let epiMean2 = 0, epiMean1 = 0, epiMax2 = 0, epiMax1 = 0, epiCount = 0;
let epiBlindfoldOk = Boolean(Fmat);
const bf1 = 0.90, bf2 = 0.85;

for (let i = 4; i < 90; i++) {
  const s2 = writeStreams.s2[i];
  reconEpi.reconstructAt(s2.t, writeStreams.s1, writeStreams.s2);
  if (i >= 24 && i % 2 === 0) {
    // Simulate 1-frame loss on target camera using peer camera's current valid sample
    const tNext = (writeStreams.s2[i + 1].t - TRUE_DT0_MS) / 1000;
    const { T, dDown } = writeTruth(tNext);
    const s1True = observePen(cam1, eye1, Rw1, T, dDown, tNext * 1000, { clickShiftPx: 0, posNoisePx: 0, angNoiseDeg: 0 });
    const s2True = observePen(cam2, eye2, Rw2, T, dDown, tNext * 1000 + TRUE_DT0_MS, { clickShiftPx: TRUE_CLICK_SHIFT_2, posNoisePx: 0, angNoiseDeg: 0 });
    const p2 = reconEpi.getEpipolarPrior(2, s1True, bf2);
    const p1 = reconEpi.getEpipolarPrior(1, s2True, bf1);
    if (!p2 || !p1 || !p2.probes.length || !p1.probes.length) { epiBlindfoldOk = false; continue; }
    for (const pr of p2.probes) if (pr.y >= bf2 * cam2.h) epiBlindfoldOk = false;
    for (const pr of p1.probes) if (pr.y >= bf1 * cam1.h) epiBlindfoldOk = false;
    const d2 = Math.min(...p2.probes.map((pr) => Math.hypot(pr.x - s2True.x, pr.y - s2True.y)));
    const d1 = Math.min(...p1.probes.map((pr) => Math.hypot(pr.x - s1True.x, pr.y - s1True.y)));
    epiMean2 += d2; epiMean1 += d1;
    if (d2 > epiMax2) epiMax2 = d2;
    if (d1 > epiMax1) epiMax1 = d1;
    epiCount++;
  }
}
epiMean2 /= Math.max(1, epiCount);
epiMean1 /= Math.max(1, epiCount);
const epiWorstMeanPx = Math.max(epiMean1, epiMean2);

// Synthetic PenPoseTracker 1-frame full-frame epipolar re-lock & stereo-gated template freeze check
const synthW = 1280, synthH = 720;
const makePenSampler = (penX, penY, penTh, bgLum = 185) => (req) => {
  const srcX = Math.max(0, Math.round(req.normX * synthW));
  const srcY = Math.max(0, Math.round(req.normY * synthH));
  const srcW = Math.max(16, Math.min(synthW - srcX, Math.round(req.normW * synthW)));
  const srcH = Math.max(16, Math.min(Math.floor(synthH * req.blindfoldRatio) - srcY, Math.round(req.normH * synthH)));
  const scale = Math.min(1, req.maxW / srcW, req.maxH / srcH);
  const w = Math.max(16, Math.round(srcW * scale));
  const h = Math.max(16, Math.round(srcH * scale));
  const data = new Uint8ClampedArray(w * h * 4);
  const ux = Math.sin(penTh), uy = Math.cos(penTh);
  const pxDir = uy, pyDir = -ux;
  for (let iy = 0; iy < h; iy++) {
    const Y = srcY + ((iy + 0.5) * srcH) / h;
    for (let ix = 0; ix < w; ix++) {
      const X = srcX + ((ix + 0.5) * srcW) / w;
      const dx = X - penX, dy = Y - penY;
      const u = dx * ux + dy * uy;
      const v = dx * pxDir + dy * pyDir;
      let lum = bgLum;
      if (u >= 0 && u <= 130 && Math.abs(v) <= 8) {
        // Textured dark pen barrel with bright silver band near top (distinctive cap cue)
        lum = u < 14 ? 42 : u < 26 ? 225 : 48 + Math.round(14 * Math.cos(v * 0.35));
      }
      const o = (iy * w + ix) * 4;
      data[o] = data[o + 1] = data[o + 2] = lum; data[o + 3] = 255;
    }
  }
  return { imageData: { data, width: w, height: h }, srcX, srcY, srcW, srcH, hdW: synthW, hdH: synthH };
};
const poseTracker = new PenPoseTracker();
const locked = poseTracker.lockAt(320 / synthW, 180 / synthH, 0.90, makePenSampler(320, 180, 0.12));
// Force lost state and teleport pen 380 px across the frame (far outside 110 px 2D lostR disk!)
poseTracker.lostFrames = 2;
poseTracker.lost = true;
const jumpX = 700, jumpY = 210, jumpTh = -0.10;
const fakeProbes = Array.from({ length: 25 }, (_, k) => ({
  x: jumpX + (k - 12) * 5.0,
  y: jumpY + (k - 12) * 1.2,
  thetaRad: jumpTh + 0.03,
}));
const relockRes = poseTracker.trackFrame(100, 0.90, makePenSampler(jumpX, jumpY, jumpTh), 384, 216, {
  epipolarPrior: { line: [-1.2 / Math.hypot(5, 1.2), 5 / Math.hypot(5, 1.2), (1.2 * jumpX - 5 * jumpY) / Math.hypot(5, 1.2)], probes: fakeProbes, thetaHatRad: jumpTh, du2Px: 0 },
  stereoMissMm: 0.4,
});
const relockErrPx = relockRes?.detected ? Math.hypot(poseTracker.x - jumpX, poseTracker.y - jumpY) : Infinity;
// Verify stereo-gated template freeze when stereoMissMm >= 2.5
const tplBefore = poseTracker.tpl.slice();
poseTracker.trackFrame(116, 0.90, makePenSampler(jumpX + 1, jumpY + 1, jumpTh, 140), 384, 216, { stereoMissMm: 4.2 });
let tplMaxDiff = 0;
for (let i = 0; i < tplBefore.length; i++) tplMaxDiff = Math.max(tplMaxDiff, Math.abs(poseTracker.tpl[i] - tplBefore[i]));
const trackerUpgradeOk = Boolean(locked) && relockErrPx < 2.0 && tplMaxDiff === 0;

// ─── Test 10 (Gate 10): Dropped Cam 1 Wave Frames Must Never Abort BA ───────

const dropWaveS1 = wave.s1.map((s, idx) =>
  idx === 45 || idx === 92 || idx === 93 ? { ...s, valid: false, confidence: 0 } : s
);
const calDrop = new StereoCalibrator({ cam1, cam2, penLengthMm: TRUE_L_MM });
const extDrop = calDrop.solveExtrinsicsFromWave(dropWaveS1, wave.s2);
const dropDtErrMs = Math.abs(extDrop.dt0Ms - TRUE_DT0_MS);
const dropBaOk = extDrop.reprojPx < 1.2 && dropDtErrMs <= 2.0;

// ─── Test 11 (Gate 11): Pen Lifted 12 mm at Start/End of Calibration L-Strokes ─

const liftedStrokePose = (x0, y0, x1, y1, dur) => (t) => {
  const u = Math.max(0, Math.min(1, t / dur));
  const nx = x0 + (x1 - x0) * u;
  const ny = y0 + (y1 - y0) * u;
  let nz = 0;
  if (u < 0.16) nz = 12.0 * smoothstep((0.16 - u) / 0.16);
  else if (u > 0.84) nz = 12.0 * smoothstep((u - 0.84) / 0.16);
  const vUp = normalize3([0.16 - 0.002 * nx, 0.38 - 0.002 * ny, 0.91]);
  return { T: add3([nx, ny, nz], scale3(vUp, TRUE_L_MM)), dDown: scale3(vUp, -1) };
};
const hLift = captureDualStreams(1.8, liftedStrokePose(-60, -10, 60, -10, 1.8));
const vLift = captureDualStreams(1.8, liftedStrokePose(-60, -35, -60, 45, 1.8));
const calLift = new StereoCalibrator({ cam1, cam2, penLengthMm: TRUE_L_MM });
calLift.extrinsics = { ...ext };
calLift.penScale = { ...penScale };
const planeLift = calLift.solvePaperPlaneFromL(hLift.s1, hLift.s2, vLift.s1, vLift.s2);
const modelLift = calLift.getCalibrationModel();
const reconLift = new StereoReconstructor(modelLift);
const liftSeries = reconLift.reconstructSeries(writeStreams.s1, writeStreams.s2);
let lTp = 0, lFp = 0, lFn = 0, lZSq = 0, lCnt = 0;
for (let i = 4; i < liftSeries.length - 4; i++) {
  const o = liftSeries[i];
  const tr = writeTruth((o.t - TRUE_DT0_MS) / 1000);
  lZSq += (o.zMm - tr.N[2]) ** 2;
  lCnt++;
  const pUp = !o.penDown, tUp = !tr.penDown;
  if (pUp && tUp) lTp++;
  else if (pUp && !tUp) lFp++;
  else if (!pUp && tUp) lFn++;
}
const liftZRmsMm = Math.sqrt(lZSq / Math.max(1, lCnt));
const liftPenUpF1 = (2 * lTp) / Math.max(1, 2 * lTp + lFp + lFn);
const liftedPlaneOk = planeLift.sigmaZMm < 0.70 && planeLift.zThreshMm < 1.55 && liftZRmsMm < 0.42 && liftPenUpF1 >= 0.93;

// ─── Check All 11 Gates ─────────────────────────────────────────────────────

const estLenFromTrueBase = penScale.Lu * TRUE_BASELINE_MM;
const dtErrMs = Math.abs(ext.dt0Ms - TRUE_DT0_MS);
const lenRelErr = Math.abs(estLenFromTrueBase - TRUE_L_MM) / TRUE_L_MM;
const du2ErrPx = Math.abs(ext.du2Px - (-TRUE_CLICK_SHIFT_2));

const checks = [
  { name: 'dt0 sync error <= 2.0 ms',         val: `${dtErrMs.toFixed(2)} ms (est ${ext.dt0Ms.toFixed(2)} vs ${TRUE_DT0_MS}; neg-dt0 live ${negStereoOk}/${negTotal})`, pass: dtErrMs <= 2.0 && negStereoOk === negTotal },
  { name: 'pen length scale error <= 3.0%',   val: `${(lenRelErr * 100).toFixed(2)}% (est ${estLenFromTrueBase.toFixed(1)} vs ${TRUE_L_MM} mm)`, pass: lenRelErr <= 0.03 },
  { name: 'nib XY RMS < 0.90 mm',             val: `${xyRmsMm.toFixed(3)} mm (dPage normErr=${dPageMaxNormErr.toExponential(1)})`, pass: xyRmsMm < 0.90 && contractOk && dPageMaxNormErr < 1e-9 },
  { name: 'nib Z RMS < 0.40 mm',              val: `${zRmsMm.toFixed(3)} mm (zThresh=${plane.zThreshMm.toFixed(2)} mm)`, pass: zRmsMm < 0.40 && plane.zThreshMm >= 0.95 },
  { name: '2mm pen-up F1 >= 95%',             val: `${(penUpF1 * 100).toFixed(1)}% (TP=${tp} FP=${fp} FN=${fn})`, pass: penUpF1 >= 0.95 },
  { name: '10-frame 1-cam fallback < 2.0mm',  val: `${fbRmsMm.toFixed(3)} mm (${fbCount}/10 frames)`, pass: fbCount >= 8 && fbRmsMm < 2.0 },
  { name: '2° bump watchdog <= 15 frames',    val: `fired at frame ${bumpFiredAt} (bumpAlert=${bumpAlertSeen})`, pass: bumpFiredAt > 0 && bumpFiredAt <= 15 && bumpAlertSeen },
  { name: 'RS 18ms/8ms de-skew accuracy',     val: `tRead=(${extRS.tRead1Ms.toFixed(1)}, ${extRS.tRead2Ms.toFixed(1)})ms | XY=${rsComp.xyRms.toFixed(3)} vs ${rsUncomp.xyRms.toFixed(3)}mm | Z=${rsComp.zRms.toFixed(3)} vs ${rsUncomp.zRms.toFixed(3)}mm`, pass: rsReadErr1 <= 6.5 && rsReadErr2 <= 6.5 && rsComp.xyRms < 0.95 && rsComp.zRms < 0.38 && rsComp.xyRms < rsUncomp.xyRms * 0.60 },
  { name: 'epipolar 1D re-lock < 2.2px mean', val: `mean=(C1:${epiMean1.toFixed(2)}, C2:${epiMean2.toFixed(2)})px max=(${epiMax1.toFixed(2)}, ${epiMax2.toFixed(2)})px | trackerRelock=${relockErrPx.toFixed(2)}px`, pass: epiBlindfoldOk && epiWorstMeanPx < 2.2 && epiMax1 < 3.8 && epiMax2 < 3.8 && trackerUpgradeOk },
  { name: 'dropped wave frames BA resilience',val: `reproj=${extDrop.reprojPx.toFixed(2)} px | dtErr=${dropDtErrMs.toFixed(2)} ms`, pass: dropBaOk },
  { name: 'lifted-ends L-stroke plane fit',   val: `sigmaZ=${planeLift.sigmaZMm.toFixed(2)}mm zThresh=${planeLift.zThreshMm.toFixed(2)}mm Z=${liftZRmsMm.toFixed(3)}mm F1=${(liftPenUpF1 * 100).toFixed(1)}%`, pass: liftedPlaneOk },
];

  const allPass = checks.every((c) => c.pass);
  if (!quiet) {
    console.log(`=== PenTop Stereo 3D Ground-Truth Harness [seed=${seed}] (${baMs.toFixed(1)} ms calibration) ===`);
    console.log(`Azimuth: ${ext.azimuthDeg.toFixed(1)}° (true ~62.3°) | Reproj: ${ext.reprojPx.toFixed(2)} px | du2: ${ext.du2Px.toFixed(2)} px (err ${du2ErrPx.toFixed(2)} px) | tRead: (${ext.tRead1Ms.toFixed(1)}, ${ext.tRead2Ms.toFixed(1)}) ms | Pivot RMS: ${penScale.pivotRmsMm.toFixed(2)} mm`);
    for (const c of checks) {
      console.log(`  [${c.pass ? 'PASS' : 'FAIL'}] ${c.name.padEnd(32)} -> ${c.val}`);
    }
  }
  return { seed, allPass, checks, xyRmsMm, zRmsMm, penUpF1, fbRmsMm, liftPenUpF1, dropReprojPx: extDrop.reprojPx };
}

let passedSeeds = 0;
for (const s of SEEDS_TO_RUN) {
  const res = runSuiteForSeed(s, multiSeedMode);
  if (res.allPass) {
    passedSeeds++;
    if (multiSeedMode) {
      console.log(`  [PASS] seed=${String(s).padEnd(8)} XY=${res.xyRmsMm.toFixed(3)}mm Z=${res.zRmsMm.toFixed(3)}mm F1=${(res.penUpF1 * 100).toFixed(1)}% FB=${res.fbRmsMm.toFixed(3)}mm dropReproj=${res.dropReprojPx.toFixed(2)}px liftF1=${(res.liftPenUpF1 * 100).toFixed(1)}%`);
    }
  } else if (multiSeedMode) {
    const failedNames = res.checks.filter((c) => !c.pass).map((c) => `${c.name} (${c.val})`).join(' ; ');
    console.log(`  [FAIL] seed=${String(s).padEnd(8)} -> ${failedNames}`);
  }
}

if (multiSeedMode) {
  console.log(`\nMULTI-SEED RESULT: ${passedSeeds} / ${SEEDS_TO_RUN.length} seeds passed ALL 11 gates!`);
  if (passedSeeds < SEEDS_TO_RUN.length) process.exit(1);
} else {
  if (passedSeeds === 0) process.exit(1);
  console.log('ALL 11 STEREO 3D GATES PASSED!');
}
