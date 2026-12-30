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
  pixelToNorm,
  pixelToRay,
  undistortPixel,
  undistortObservation,
  triangulateCapRays,
  intersectBarrelPlanes,
  captureBackgroundPatches,
  matchBackgroundPatches,
  solveRotationFromMatches,
  applyCameraBumpRotation,
  recoverClockDrift1D,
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

// ─── Dedicated Optics, Distortion, Clock-Drift & Bump-Recovery Gates (12–15) ─

function runOpticsDriftBumpSuite(quiet = false) {
  resetRng(20261229);

  // ── Gate 12: Radial distortion projectPoint <-> pixelToNorm round-trip (< 1e-10) ──
  const camDist = makeIntrinsics(1280, 720, 0.785, {
    fovRatio: 0.72,
    cxRatio: 0.515,
    cyRatio: 0.485,
    k1: -0.18,
    k2: 0.04,
  });
  const camScaled = makeIntrinsics(1920, 1080, 0.785, {
    w: 1280,
    h: 720,
    f: 960,
    cx: 650,
    cy: 350,
    k1: -0.12,
    k2: 0.03,
  });
  const camClamp = makeIntrinsics(1280, 720, 0.785, { k1: -2.5, k2: 1.9 });
  const intrScaleOk =
    Math.abs(camScaled.f - 1440) < 1e-9 &&
    Math.abs(camScaled.cx - 975) < 1e-9 &&
    Math.abs(camScaled.cy - 525) < 1e-9 &&
    camScaled.k1 === -0.12 &&
    camScaled.k2 === 0.03 &&
    camClamp.k1 === -0.8 &&
    camClamp.k2 === 0.8;

  let maxNormRoundTripErr = 0;
  let maxUndistPxErr = 0;
  for (let iy = 0; iy <= 12; iy++) {
    const yn = -0.38 + (0.76 * iy) / 12;
    for (let ix = 0; ix <= 16; ix++) {
      const xn = -0.65 + (1.30 * ix) / 16;
      const Z = 400.0;
      const uv = projectPoint(camDist, [xn * Z, yn * Z, Z]);
      const [xn2, yn2] = pixelToNorm(camDist, uv[0], uv[1]);
      maxNormRoundTripErr = Math.max(maxNormRoundTripErr, Math.hypot(xn2 - xn, yn2 - yn));
      const [ux, uy] = undistortPixel(camDist, uv[0], uv[1]);
      const uIdeal = camDist.cx + camDist.f * xn;
      const vIdeal = camDist.cy + camDist.f * yn;
      maxUndistPxErr = Math.max(maxUndistPxErr, Math.hypot(ux - uIdeal, uy - vIdeal));
    }
  }
  // Verify undistortObservation with du2Px shift on a corner barrel
  const cap3D = [-190, -110, 420];
  const barDir3D = normalize3([0.22, 0.94, -0.26]);
  const pCapD = projectPoint(camDist, cap3D);
  const pMidD = projectPoint(camDist, add3(cap3D, scale3(barDir3D, 40)));
  const dLen = Math.hypot(pMidD[0] - pCapD[0], pMidD[1] - pCapD[1]);
  const uxD = (pMidD[0] - pCapD[0]) / dLen;
  const uyD = (pMidD[1] - pCapD[1]) / dLen;
  const obsU = undistortObservation(camDist, pCapD[0] + 6 * uxD, pCapD[1] + 6 * uyD, uxD, uyD, -6);
  const pCapIdeal = [camDist.cx + camDist.f * (cap3D[0] / cap3D[2]), camDist.cy + camDist.f * (cap3D[1] / cap3D[2])];
  const obsCapErrPx = Math.hypot(obsU.x - pCapIdeal[0], obsU.y - pCapIdeal[1]);
  const gate12Pass = intrScaleOk && maxNormRoundTripErr < 1e-10 && maxUndistPxErr < 1e-7 && obsCapErrPx < 1e-6;

  // ── Gate 13: Synthetic stereo calibration + IEKF tracking with distorted cameras ──
  const cam1D = makeIntrinsics(1280, 720, 0.785, { fovRatio: 0.81, cx: 658, cy: 344, k1: -0.15, k2: 0.025 });
  const cam2D = makeIntrinsics(1280, 720, 0.701, { fovRatio: 0.68, cx: 622, cy: 374, k1: -0.15, k2: 0.02 });
  const captureDistDual = (durSec, poseFn, { posNoise = 0.65, angNoise = 0.25 } = {}) => {
    const s1 = [], s2 = [];
    for (let tMs = 0; tMs <= durSec * 1000; tMs += 1000 / 30) {
      const tj = tMs + randN(0.6);
      const { T, dDown } = poseFn(tj / 1000);
      s1.push(observePen(cam1D, eye1, Rw1, T, dDown, tj, { clickShiftPx: 0, posNoisePx: posNoise, angNoiseDeg: angNoise }));
    }
    for (let tMs = 0; tMs <= durSec * 1000; tMs += 1000 / 60) {
      const tj = tMs + randN(0.4);
      const { T, dDown } = poseFn(tj / 1000);
      s2.push(observePen(cam2D, eye2, Rw2, T, dDown, tj + TRUE_DT0_MS, {
        clickShiftPx: TRUE_CLICK_SHIFT_2,
        posNoisePx: posNoise,
        angNoiseDeg: angNoise,
      }));
    }
    return { s1, s2 };
  };

  const smoothstep = (u) => {
    const c = Math.max(0, Math.min(1, u));
    return c * c * c * (10 + c * (-15 + 6 * c));
  };
  const wavePoseD = (t) => ({
    T: [85 * Math.sin(1.7 * t) + 18 * Math.cos(3.1 * t), 65 * Math.sin(2.3 * t + 0.6), 140 + 52 * Math.cos(1.3 * t + 0.3)],
    dDown: normalize3([-0.20 + 0.35 * Math.sin(2.1 * t + 0.4), -0.30 + 0.25 * Math.cos(1.9 * t), -0.88]),
  });
  const pivotPoseD = (t) => {
    const ang = 2.0 * Math.PI * 0.85 * t, tilt = 22 * DEG;
    const vUp = normalize3([0.15 + Math.sin(tilt) * Math.cos(ang), 0.35 + Math.sin(tilt) * Math.sin(ang), Math.cos(tilt)]);
    return { T: add3([5, -10, 0], scale3(vUp, TRUE_L_MM)), dDown: scale3(vUp, -1) };
  };
  const strokePoseD = (x0, y0, x1, y1, dur) => (t) => {
    const u = Math.max(0, Math.min(1, t / dur));
    const nx = x0 + (x1 - x0) * u, ny = y0 + (y1 - y0) * u;
    const vUp = normalize3([0.16 - 0.002 * nx, 0.38 - 0.002 * ny, 0.91]);
    return { T: add3([nx, ny, 0], scale3(vUp, TRUE_L_MM)), dDown: scale3(vUp, -1) };
  };
  const writeTruthD = (t) => {
    const period = 0.8, wordIdx = Math.floor(t / period), segU = (t % period) / period;
    let z = 0.0;
    if (segU >= 0.72 && segU <= 0.96) {
      if (segU < 0.76) z = 2.0 * smoothstep((segU - 0.72) / 0.04);
      else if (segU > 0.92) z = 2.0 * smoothstep((0.96 - segU) / 0.04);
      else z = 2.0;
    }
    const shiftFrac = smoothstep((segU - 0.74) / 0.20);
    const anchorX = -55 + 22.4 * (wordIdx + shiftFrac) + 11;
    const nx = -55 + 28 * t + 7 * Math.sin(2 * Math.PI * 2.5 * t);
    const ny = 9 * Math.sin(2 * Math.PI * 3.5 * t);
    const vUp = normalize3([0.14 - (nx - anchorX) / (0.45 * TRUE_L_MM), 0.36 - ny / (0.45 * TRUE_L_MM), 0.90]);
    const N = [nx, ny, z];
    return { N, T: add3(N, scale3(vUp, TRUE_L_MM)), dDown: scale3(vUp, -1), penDown: z < 1.0 };
  };

  const waveD = captureDistDual(10, wavePoseD);
  const pivD = captureDistDual(2.2, pivotPoseD);
  const hD = captureDistDual(1.6, strokePoseD(-60, -10, 60, -10, 1.6));
  const vD = captureDistDual(1.6, strokePoseD(-60, -35, -60, 45, 1.6));
  const writeD = captureDistDual(4.0, writeTruthD);

  const calD = new StereoCalibrator({ cam1: cam1D, cam2: cam2D, penLengthMm: TRUE_L_MM });
  const extD = calD.solveExtrinsicsFromWave(waveD.s1, waveD.s2);
  const psD = calD.solvePenLengthFromPivot(pivD.s1, pivD.s2, TRUE_L_MM);
  calD.solvePaperPlaneFromL(hD.s1, hD.s2, vD.s1, vD.s2);
  const modelD = calD.getCalibrationModel();
  const reconD = new StereoReconstructor(modelD);
  const serD = reconD.reconstructSeries(writeD.s1, writeD.s2);
  let mxD = 0, myD = 0, nD = 0;
  for (let i = 4; i < serD.length - 4; i++) {
    const tr = writeTruthD((serD[i].t - TRUE_DT0_MS) / 1000);
    mxD += serD[i].xMm - tr.N[0]; myD += serD[i].yMm - tr.N[1]; nD++;
  }
  mxD /= nD; myD /= nD;
  let xySqD = 0, zSqD = 0, tpD = 0, fpD = 0, fnD = 0;
  for (let i = 4; i < serD.length - 4; i++) {
    const o = serD[i], tr = writeTruthD((o.t - TRUE_DT0_MS) / 1000);
    xySqD += (o.xMm - mxD - tr.N[0]) ** 2 + (o.yMm - myD - tr.N[1]) ** 2;
    zSqD += (o.zMm - tr.N[2]) ** 2;
    const pUp = !o.penDown, tUp = !tr.penDown;
    if (pUp && tUp) tpD++; else if (pUp && !tUp) fpD++; else if (!pUp && tUp) fnD++;
  }
  const distXyRms = Math.sqrt(xySqD / nD);
  const distZRms = Math.sqrt(zSqD / nD);
  const distF1 = (2 * tpD) / Math.max(1, 2 * tpD + fpD + fnD);
  const distLenErr = Math.abs(psD.Lu * TRUE_BASELINE_MM - TRUE_L_MM) / TRUE_L_MM;
  // Also verify epipolar prior accuracy (probes & distorted tangent line) on distorted cameras
  let epiDistMaxLineErr = 0, epiDistMaxProbeErr = 0;
  for (let i = 10; i < 40; i += 2) {
    reconD.reconstructAt(writeD.s2[i].t, writeD.s1, writeD.s2);
    const tTrue = (writeD.s2[i].t - TRUE_DT0_MS) / 1000;
    const { T, dDown } = writeTruthD(tTrue);
    const s1T = observePen(cam1D, eye1, Rw1, T, dDown, tTrue * 1000, { clickShiftPx: 0, posNoisePx: 0, angNoiseDeg: 0 });
    const s2T = observePen(cam2D, eye2, Rw2, T, dDown, tTrue * 1000 + TRUE_DT0_MS, { clickShiftPx: TRUE_CLICK_SHIFT_2, posNoisePx: 0, angNoiseDeg: 0 });
    const p2Full = reconD.getEpipolarPrior(2, s1T, 0.90, { needProbes: true });
    const p1Fast = reconD.getEpipolarPrior(1, s2T, 0.90, { needProbes: false });
    const dLine2 = Math.abs(p2Full.line[0] * s2T.x + p2Full.line[1] * s2T.y + p2Full.line[2]);
    const dLine1 = Math.abs(p1Fast.line[0] * s1T.x + p1Fast.line[1] * s1T.y + p1Fast.line[2]);
    const dPr2 = Math.min(...p2Full.probes.map((pr) => Math.hypot(pr.x - s2T.x, pr.y - s2T.y)));
    epiDistMaxLineErr = Math.max(epiDistMaxLineErr, dLine1, dLine2);
    epiDistMaxProbeErr = Math.max(epiDistMaxProbeErr, dPr2);
  }
  const roundTripIntrOk =
    modelD.cam1.k1 === -0.15 && modelD.cam1.k2 === 0.025 && modelD.cam1.cx === 658 &&
    modelD.cam2.k1 === -0.15 && modelD.cam2.k2 === 0.02 && modelD.cam2.cx === 622;
  const gate13Pass =
    roundTripIntrOk &&
    extD.reprojPx < 1.2 &&
    Math.abs(extD.dt0Ms - TRUE_DT0_MS) <= 2.0 &&
    distLenErr <= 0.03 &&
    distXyRms < 0.90 &&
    distZRms < 0.40 &&
    distF1 >= 0.95 &&
    epiDistMaxLineErr < 3.0 &&
    epiDistMaxProbeErr < 3.5;

  // ── Gate 14: Slow online dt0Ms clock-drift tracker (+6 ms drift & 2 px bias rejection) ──
  const buildTrueCalib = (c1, c2) => {
    const Rtrue = mul3x3(Rw2, transpose3(Rw1));
    const tMmTrue = mul3x3Vec(Rw2, sub3(eye1, eye2));
    const baseMm = Math.hypot(tMmTrue[0], tMmTrue[1], tMmTrue[2]);
    const tUnit = scale3(tMmTrue, 1 / baseMm);
    const p0w = mul3x3Vec(Rw1, sub3([0, 0, 0], eye1));
    const p0 = scale3(p0w, 1 / baseMm);
    const ex = mul3x3Vec(Rw1, [1, 0, 0]);
    const ey = mul3x3Vec(Rw1, [0, 1, 0]);
    const np = mul3x3Vec(Rw1, [0, 0, 1]);
    return {
      cam1: { ...c1 },
      cam2: { ...c2 },
      penLengthMm: TRUE_L_MM,
      R: Rtrue,
      t: tUnit,
      dt0Ms: TRUE_DT0_MS,
      du2Px: -TRUE_CLICK_SHIFT_2,
      tRead1Ms: 0,
      tRead2Ms: 0,
      Lu: TRUE_L_MM / baseMm,
      scaleMm: baseMm,
      p0,
      ex,
      ey,
      np,
      sigmaZMm: 0.25,
      zThreshMm: 0.95,
    };
  };
  const exactCalib = buildTrueCalib(cam1, cam2);
  // Bounded desk writing trajectory (oscillates left/right & up/down across all 2 s windows)
  const driftPose = (t) => {
    const nx = 42 * Math.sin(2 * Math.PI * 0.52 * t) + 12 * Math.sin(2 * Math.PI * 1.85 * t);
    const ny = 18 * Math.sin(2 * Math.PI * 1.15 * t) + 7 * Math.cos(2 * Math.PI * 2.4 * t);
    const vUp = normalize3([0.14 - nx / (0.65 * TRUE_L_MM), 0.36 - ny / (0.65 * TRUE_L_MM), 0.91]);
    return { T: add3([nx, ny, 0], scale3(vUp, TRUE_L_MM)), dDown: scale3(vUp, -1) };
  };
  const runLiveDriftSim = (durSec, extraDt0Ms, cam1BiasPx = 0) => {
    const r = new StereoReconstructor(exactCalib);
    const dt1 = 1000 / 30, dt2 = 1000 / 60;
    let nextT1 = 0, nextT2 = 0;
    const endMs = durSec * 1000;
    while (nextT1 <= endMs || nextT2 <= endMs) {
      const t1 = nextT1 <= endMs ? nextT1 : Infinity;
      const t2 = nextT2 <= endMs ? nextT2 + TRUE_DT0_MS + extraDt0Ms : Infinity;
      if (t1 <= t2) {
        const { T, dDown } = driftPose(nextT1 / 1000);
        const s = observePen(cam1, eye1, Rw1, T, dDown, nextT1, { clickShiftPx: 0, posNoisePx: 0.35, angNoiseDeg: 0.20 });
        s.x += cam1BiasPx;
        r.pushCam1(s);
        nextT1 += dt1;
      } else {
        const { T, dDown } = driftPose(nextT2 / 1000);
        const s = observePen(cam2, eye2, Rw2, T, dDown, nextT2 + TRUE_DT0_MS + extraDt0Ms, {
          clickShiftPx: TRUE_CLICK_SHIFT_2,
          posNoisePx: 0.35,
          angNoiseDeg: 0.20,
        });
        r.pushCam2(s);
        r.reconstructLatest();
        nextT2 += dt2;
      }
    }
    return r;
  };

  const reconPlus6 = runLiveDriftSim(96, 6.0, 0);
  const driftPlus6 = reconPlus6.getClockDriftMs();
  const effDtPlus6 = reconPlus6.dt0Ms;
  reconPlus6.reset();
  const driftAfterReset = reconPlus6.getClockDriftMs();

  const reconBias2px = runLiveDriftSim(32, 0.0, 2.0);
  const driftBias2px = reconBias2px.getClockDriftMs();

  const gate14Pass =
    driftPlus6 >= 4.5 &&
    driftPlus6 <= 7.0 &&
    Math.abs(effDtPlus6 - (TRUE_DT0_MS + driftPlus6)) < 1e-9 &&
    driftAfterReset === 0 &&
    Math.abs(driftBias2px) < 0.35;

  // ── Gate 15: 1-Frame Static-Background Bump Detector + 3-DOF svd3x3 Rotation Recovery ──
  const bgW = 320, bgH = 180;
  const scaleCam = (cam, sw, sh) => ({
    ...cam,
    w: sw,
    h: sh,
    f: cam.f * (sw / cam.w),
    cx: cam.cx * (sw / cam.w),
    cy: cam.cy * (sh / cam.h),
  });
  // Smooth continuous textured 3D room environment on the unit sphere (multi-frequency corners & bookshelves)
  const roomLuma = (r) => {
    const u = Math.atan2(r[0], r[2]);
    const v = Math.asin(Math.max(-1, Math.min(1, r[1])));
    const tex =
      128 +
      42 * Math.sin(24 * u) * Math.cos(26 * v) +
      30 * Math.cos(41 * u + 17 * v) +
      24 * Math.sin(13 * u - 39 * v) +
      18 * Math.sin(59 * u) * Math.sin(53 * v);
    return Math.max(8, Math.min(247, tex));
  };
  const renderBgFrame = (camFull, dR, { headShiftX = 0, headShiftY = 0, noiseStd = 0 } = {}) => {
    const camS = scaleCam(camFull, bgW, bgH);
    const dRt = transpose3(dR);
    const out = new Uint8Array(bgW * bgH);
    const headCx = bgW * 0.5 + headShiftX;
    const headCy = bgH * 0.50 + headShiftY;
    for (let y = 0; y < bgH; y++) {
      for (let x = 0; x < bgW; x++) {
        // Simulated moving writer head/shoulders in center column
        const hx = (x - headCx) / (bgW * 0.14);
        const hy = (y - headCy) / (bgH * 0.24);
        let lum;
        if (hx * hx + hy * hy < 1.0) {
          lum = 45 + 15 * Math.sin(0.35 * (x - headCx)) * Math.cos(0.35 * (y - headCy));
        } else {
          const rNew = pixelToRay(camS, x, y);
          const rOld = mul3x3Vec(dRt, rNew);
          lum = roomLuma(rOld);
        }
        if (noiseStd > 0) lum += randN(noiseStd);
        out[y * bgW + x] = Math.max(0, Math.min(255, Math.round(lum)));
      }
    }
    return out;
  };
  const rotErrDeg = (Rtrue, Rest) => {
    const d = mul3x3(transpose3(Rtrue), Rest);
    const tr = d[0][0] + d[1][1] + d[2][2];
    return Math.acos(Math.max(-1, Math.min(1, 0.5 * (tr - 1)))) / DEG;
  };
  const eval3DBumpError = (calFixed, Rw1Cur, Rw2Cur) => {
    let maxMissMm = 0, sqNib = 0, cnt = 0;
    for (let i = 0; i < 20; i++) {
      const t = i * 0.15;
      const { T, dDown } = driftPose(t);
      const Ntrue = add3(T, scale3(dDown, TRUE_L_MM));
      const p1 = observePen(calFixed.cam1, eye1, Rw1Cur, T, dDown, 0, { clickShiftPx: 0, posNoisePx: 0, angNoiseDeg: 0 });
      const p2 = observePen(calFixed.cam2, eye2, Rw2Cur, T, dDown, 0, { clickShiftPx: TRUE_CLICK_SHIFT_2, posNoisePx: 0, angNoiseDeg: 0 });
      const tri = triangulateCapRays(calFixed.cam1, calFixed.cam2, calFixed.R, calFixed.t, p1.x, p1.y, p2.x, p2.y, calFixed.du2Px, p2.ux, p2.uy);
      const bar = intersectBarrelPlanes(calFixed.cam1, calFixed.cam2, calFixed.R, p1.x, p1.y, p1.ux, p1.uy, p2.x, p2.y, p2.ux, p2.uy, calFixed.du2Px);
      if (!tri.valid || !bar) return { maxMissMm: Infinity, nibRmsMm: Infinity };
      maxMissMm = Math.max(maxMissMm, tri.dMiss * calFixed.scaleMm);
      const N1 = add3(tri.T, scale3(bar.d, calFixed.Lu));
      const rel = sub3(N1, calFixed.p0);
      const xMm = dot3(rel, calFixed.ex) * calFixed.scaleMm;
      const yMm = dot3(rel, calFixed.ey) * calFixed.scaleMm;
      const zMm = dot3(rel, calFixed.np) * calFixed.scaleMm;
      sqNib += (xMm - Ntrue[0]) ** 2 + (yMm - Ntrue[1]) ** 2 + (zMm - Ntrue[2]) ** 2;
      cnt++;
    }
    return { maxMissMm, nibRmsMm: Math.sqrt(sqNib / Math.max(1, cnt)) };
  };

  // Exact algebraic identity check (< 1e-9 mm) for BOTH Cam 2 and Cam 1 rotations
  const dR2True = rodrigues(scale3(normalize3([0.75, -0.55, 0.36]), 2.5 * DEG));
  const dR1True = rodrigues(scale3(normalize3([0.92, 0.25, -0.30]), 2.5 * DEG));
  const alg2 = eval3DBumpError(applyCameraBumpRotation(exactCalib, 2, dR2True), Rw1, mul3x3(dR2True, Rw2));
  const alg1 = eval3DBumpError(applyCameraBumpRotation(exactCalib, 1, dR1True), mul3x3(dR1True, Rw1), Rw2);
  const algMaxErr = Math.max(alg2.maxMissMm, alg2.nibRmsMm, alg1.maxMissMm, alg1.nibRmsMm);

  const I3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const horizonBg = Math.floor(bgH * 0.72);
  // Cam 2 simulated 2.5° bump + moving head
  const bg2Ref = renderBgFrame(cam2, I3);
  const ref2 = captureBackgroundPatches(bg2Ref, bgW, bgH, { horizonY: horizonBg, marginFrac: 0.28, maxPatches: 24, patchR: 6 });
  const bg2Bump = renderBgFrame(cam2, dR2True, { headShiftX: 18, headShiftY: -6 });
  const m2 = matchBackgroundPatches(ref2, bg2Bump, bgW, bgH, { searchR: 20, minZncc: 0.72, fullW: cam2.w, fullH: cam2.h });
  const sol2 = m2.ok ? solveRotationFromMatches(cam2, m2.pairs) : null;
  const angErr2 = sol2 ? rotErrDeg(dR2True, sol2.dR) : Infinity;
  const rec2 = sol2 ? eval3DBumpError(applyCameraBumpRotation(exactCalib, 2, sol2.dR), Rw1, mul3x3(dR2True, Rw2)) : { maxMissMm: Infinity, nibRmsMm: Infinity };

  // Cam 1 simulated 2.5° laptop lid tilt + moving head
  const bg1Ref = renderBgFrame(cam1, I3);
  const ref1 = captureBackgroundPatches(bg1Ref, bgW, bgH, { horizonY: horizonBg, marginFrac: 0.28, maxPatches: 24, patchR: 6 });
  const bg1Bump = renderBgFrame(cam1, dR1True, { headShiftX: -16, headShiftY: 5 });
  const m1 = matchBackgroundPatches(ref1, bg1Bump, bgW, bgH, { searchR: 20, minZncc: 0.72, fullW: cam1.w, fullH: cam1.h });
  const sol1 = m1.ok ? solveRotationFromMatches(cam1, m1.pairs) : null;
  const angErr1 = sol1 ? rotErrDeg(dR1True, sol1.dR) : Infinity;
  const rec1 = sol1 ? eval3DBumpError(applyCameraBumpRotation(exactCalib, 1, sol1.dR), mul3x3(dR1True, Rw1), Rw2) : { maxMissMm: Infinity, nibRmsMm: Infinity };

  // Static background (< 0.3 px shift) with moving head + noise -> "tracker slide, not bump"
  const bg1Slide = renderBgFrame(cam1, I3, { headShiftX: 22, headShiftY: 8, noiseStd: 1.0 });
  const mSlide = matchBackgroundPatches(ref1, bg1Slide, bgW, bgH, { searchR: 20, minZncc: 0.72, fullW: cam1.w, fullH: cam1.h });
  const slideClassifiedOk = mSlide.ok && mSlide.medianShiftPx < 0.3;

  const gate15Pass =
    algMaxErr < 1e-9 &&
    m2.ok && angErr2 < 0.10 && rec2.nibRmsMm < 0.30 && rec2.maxMissMm < 0.30 &&
    m1.ok && angErr1 < 0.10 && rec1.nibRmsMm < 0.30 && rec1.maxMissMm < 0.30 &&
    slideClassifiedOk;

  // ── Gate 16: 8.0° Cam-2 & Cam-1 bump recovery via SO(3) 2-ray RANSAC + updateCalibrationPose ──
  const exclRect = { x0: 128, y0: 36, x1: 192, y1: 132 };
  const refExcl = captureBackgroundPatches(bg2Ref, bgW, bgH, {
    horizonY: horizonBg,
    marginFrac: 0.28,
    maxPatches: 24,
    patchR: 6,
    excludeRect: exclRect,
  });
  const exclOk =
    refExcl.patches.length >= 12 &&
    refExcl.patches.every(
      (p) => p.x + 6 < exclRect.x0 || p.x - 6 > exclRect.x1 || p.y + 6 < exclRect.y0 || p.y - 6 > exclRect.y1
    );

  const dR2Big = rodrigues(scale3(normalize3([0.62, -0.70, 0.35]), 8.0 * DEG));
  const dR1Big = rodrigues(scale3(normalize3([0.85, 0.42, -0.32]), 8.0 * DEG));

  const bg2Big = renderBgFrame(cam2, dR2Big, { headShiftX: 24, headShiftY: -10 });
  const m2Big = matchBackgroundPatches(ref2, bg2Big, bgW, bgH, {
    searchR: 44,
    minZncc: 0.72,
    fullW: cam2.w,
    fullH: cam2.h,
    cam: cam2,
  });
  const sol2Big = m2Big.ok ? solveRotationFromMatches(cam2, m2Big.pairs) : null;
  const angErr2Big = sol2Big ? rotErrDeg(dR2Big, sol2Big.dR) : Infinity;
  const calFixed2Big = sol2Big ? applyCameraBumpRotation(exactCalib, 2, sol2Big.dR) : null;
  const rec2Big = calFixed2Big
    ? eval3DBumpError(calFixed2Big, Rw1, mul3x3(dR2Big, Rw2))
    : { maxMissMm: Infinity, nibRmsMm: Infinity };

  const bg1Big = renderBgFrame(cam1, dR1Big, { headShiftX: -22, headShiftY: 9 });
  const m1Big = matchBackgroundPatches(ref1, bg1Big, bgW, bgH, {
    searchR: 44,
    minZncc: 0.72,
    fullW: cam1.w,
    fullH: cam1.h,
    cam: cam1,
  });
  const sol1Big = m1Big.ok ? solveRotationFromMatches(cam1, m1Big.pairs) : null;
  const angErr1Big = sol1Big ? rotErrDeg(dR1Big, sol1Big.dR) : Infinity;
  const calFixed1Big = sol1Big ? applyCameraBumpRotation(exactCalib, 1, sol1Big.dR) : null;
  const rec1Big = calFixed1Big
    ? eval3DBumpError(calFixed1Big, mul3x3(dR1Big, Rw1), Rw2)
    : { maxMissMm: Infinity, nibRmsMm: Infinity };

  const bumpRecMetaOk =
    Boolean(calFixed2Big?.bumpRecoveries?.length === 1) &&
    calFixed2Big.bumpRecoveries[0].camIndex === 2 &&
    !exactCalib.bumpRecoveries;

  const reconPose = new StereoReconstructor(exactCalib);
  reconPose.dt0DriftMs = 4.25;
  reconPose.pushCam1({ t: 100, x: 600, y: 300, ux: 0, uy: 1, valid: true, confidence: 95 });
  reconPose.pushCam2({ t: 137, x: 620, y: 310, ux: 0, uy: 1, valid: true, confidence: 95 });
  reconPose._live.meanTx = 0.14;
  reconPose._live.meanTy = -0.22;
  reconPose._live.hasMeanTilt = true;
  reconPose.bumpWarning = true;
  reconPose.bumpAlert = true;
  if (calFixed2Big) reconPose.updateCalibrationPose(calFixed2Big);
  const posePreservedOk =
    Math.abs(reconPose.getClockDriftMs() - 4.25) < 1e-9 &&
    Math.abs(reconPose.dt0Ms - (exactCalib.dt0Ms + 4.25)) < 1e-9 &&
    reconPose.buf1.length === 1 &&
    reconPose.buf2.length === 1 &&
    reconPose._live.meanTx === 0.14 &&
    reconPose._live.meanTy === -0.22 &&
    reconPose._live.hasMeanTilt === true &&
    reconPose.bumpWarning === false &&
    reconPose.bumpAlert === false;

  const gate16Pass =
    exclOk &&
    m2Big.ok &&
    m2Big.inliers >= 10 &&
    angErr2Big < 0.15 &&
    rec2Big.nibRmsMm < 0.35 &&
    m1Big.ok &&
    m1Big.inliers >= 10 &&
    angErr1Big < 0.15 &&
    rec1Big.nibRmsMm < 0.35 &&
    bumpRecMetaOk &&
    posePreservedOk;

  // ── Gate 17: reconstructSeries splicing across a 220 ms Cam-2 frame-drop hole ──
  const holeStreams = captureDualStreams(4.0, writeTruthD);
  const holeStartMs = 1000.0;
  const holeEndMs = 1220.0;
  const s2WithHole = holeStreams.s2.filter((s) => s.t < holeStartMs || s.t > holeEndMs);
  const reconHole = new StereoReconstructor(exactCalib);
  const holeSeries = reconHole.reconstructSeries(holeStreams.s1, s2WithHole);
  const splicedInHole = holeSeries.filter((o) => o.t > holeStartMs + 5 && o.t < holeEndMs - 5);
  let holeMaxGapMs = 0;
  let prevHoleT = null;
  for (const o of holeSeries) {
    if (o.t >= holeStartMs - 50 && o.t <= holeEndMs + 50) {
      if (prevHoleT !== null) holeMaxGapMs = Math.max(holeMaxGapMs, o.t - prevHoleT);
      prevHoleT = o.t;
    }
  }
  let holeSq = 0;
  let holeFallbackOnly = splicedInHole.length >= 5;
  for (const o of splicedInHole) {
    if (!o.fallback || !o.valid) holeFallbackOnly = false;
    const tr = writeTruthD((o.t - TRUE_DT0_MS) / 1000);
    holeSq += (o.xMm - tr.N[0]) ** 2 + (o.yMm - tr.N[1]) ** 2;
  }
  const holeXyRmsMm = splicedInHole.length > 0 ? Math.sqrt(holeSq / splicedInHole.length) : Infinity;
  let holeStereoSq = 0, holeStereoCnt = 0;
  for (let i = 4; i < holeSeries.length - 4; i++) {
    const o = holeSeries[i];
    if (o.fallback) continue;
    const tr = writeTruthD((o.t - TRUE_DT0_MS) / 1000);
    holeStereoSq += (o.xMm - tr.N[0]) ** 2 + (o.yMm - tr.N[1]) ** 2;
    holeStereoCnt++;
  }
  const holeStereoRmsMm = holeStereoCnt > 0 ? Math.sqrt(holeStereoSq / holeStereoCnt) : Infinity;
  const gate17Pass =
    holeFallbackOnly &&
    splicedInHole.length >= 5 &&
    holeMaxGapMs < 55 &&
    holeXyRmsMm < 2.2 &&
    holeStereoRmsMm < 0.90;

  // ── Gate 18: refineWithAllSteps with 30% elevated air-hover tails in Steps 3–4 ──
  const hover30Stroke = (x0, y0, x1, y1, dur) => (t) => {
    const u = Math.max(0, Math.min(1, t / dur));
    const nx = x0 + (x1 - x0) * u;
    const ny = y0 + (y1 - y0) * u;
    let nz = 0;
    if (u < 0.30) nz = 14.0 * smoothstep((0.30 - u) / 0.14);
    else if (u > 0.70) nz = 14.0 * smoothstep((u - 0.70) / 0.14);
    const vUp = normalize3([0.16 - 0.002 * nx, 0.38 - 0.002 * ny, 0.91]);
    return { T: add3([nx, ny, nz], scale3(vUp, TRUE_L_MM)), dDown: scale3(vUp, -1) };
  };
  const wave30 = captureDualStreams(10, wavePoseD);
  const piv30 = captureDualStreams(2.2, pivotPoseD);
  const h30 = captureDualStreams(2.0, hover30Stroke(-60, -10, 60, -10, 2.0));
  const v30 = captureDualStreams(2.0, hover30Stroke(-60, -35, -60, 45, 2.0));
  const cal30 = new StereoCalibrator({ cam1, cam2, penLengthMm: TRUE_L_MM });
  cal30.solveExtrinsicsFromWave(wave30.s1, wave30.s2);
  cal30.solvePenLengthFromPivot(piv30.s1, piv30.s2, TRUE_L_MM);
  const plane30 = cal30.solvePaperPlaneFromL(h30.s1, h30.s2, v30.s1, v30.s2);
  const model30 = cal30.getCalibrationModel();
  const recon30 = new StereoReconstructor(model30);
  const ser30 = recon30.reconstructSeries(holeStreams.s1, holeStreams.s2);
  let zSq30 = 0, cnt30 = 0, tp30 = 0, fp30 = 0, fn30 = 0;
  for (let i = 4; i < ser30.length - 4; i++) {
    const o = ser30[i];
    const tr = writeTruthD((o.t - TRUE_DT0_MS) / 1000);
    zSq30 += (o.zMm - tr.N[2]) ** 2;
    cnt30++;
    const pUp = !o.penDown, tUp = !tr.penDown;
    if (pUp && tUp) tp30++;
    else if (pUp && !tUp) fp30++;
    else if (!pUp && tUp) fn30++;
  }
  const zRms30 = Math.sqrt(zSq30 / Math.max(1, cnt30));
  const f1_30 = (2 * tp30) / Math.max(1, 2 * tp30 + fp30 + fn30);
  const gate18Pass = plane30.sigmaZMm < 0.70 && plane30.zThreshMm < 1.55 && zRms30 < 0.42 && f1_30 >= 0.93;

  // ── Gate 19: 0.7 deg full-page plane tilt (+-1.95 mm paper Z offset at y = +160 mm) ──
  const testPaperZBias = (zBiasMm) => {
    const biasedTruth = (t) => {
      const tr = writeTruthD(t);
      return {
        T: [tr.T[0], tr.T[1], tr.T[2] + zBiasMm],
        dDown: tr.dDown,
        N: [tr.N[0], tr.N[1], tr.N[2] + zBiasMm],
        penDown: tr.penDown,
      };
    };
    const st = captureDualStreams(4.0, biasedTruth);
    const reconOff = new StereoReconstructor(exactCalib);
    const ser = reconOff.reconstructSeries(st.s1, st.s2);
    let xySq = 0, zSq = 0, cnt = 0, tp = 0, fp = 0, fn = 0;
    for (let i = 4; i < ser.length - 4; i++) {
      const o = ser[i];
      const tr = writeTruthD((o.t - TRUE_DT0_MS) / 1000);
      xySq += (o.xMm - tr.N[0]) ** 2 + (o.yMm - tr.N[1]) ** 2;
      zSq += (o.zMm - tr.N[2]) ** 2;
      cnt++;
      const pUp = !o.penDown, tUp = !tr.penDown;
      if (pUp && tUp) tp++;
      else if (pUp && !tUp) fp++;
      else if (!pUp && tUp) fn++;
    }
    const xyRms = Math.sqrt(xySq / Math.max(1, cnt));
    const zRms = Math.sqrt(zSq / Math.max(1, cnt));
    const f1 = (2 * tp) / Math.max(1, 2 * tp + fp + fn);
    // Also verify live mode converges bz on the second half without pre-seeding
    const reconLive = new StereoReconstructor(exactCalib);
    let liveLastBz = 0;
    for (let i = 0; i < st.s2.length; i++) {
      const s = reconLive.reconstructAt(st.s2[i].t, st.s1, st.s2);
      if (s && Number.isFinite(s.bz)) liveLastBz = s.bz;
    }
    return { xyRms, zRms, f1, liveLastBz };
  };
  const tiltPlus = testPaperZBias(+1.95);
  const tiltMinus = testPaperZBias(-1.95);
  const gate19Pass =
    tiltPlus.xyRms < 0.95 && tiltPlus.zRms < 0.50 && tiltPlus.f1 >= 0.92 && Math.abs(tiltPlus.liveLastBz - 1.95) < 0.65 &&
    tiltMinus.xyRms < 0.95 && tiltMinus.zRms < 0.50 && tiltMinus.f1 >= 0.92 && Math.abs(tiltMinus.liveLastBz - (-1.95)) < 0.65;

  // ── Gate 20: Step-2 pivot with 15% corrupted hover/slide tails + rejection of bad sliding pivot ──
  const pivHoverPose = (t) => {
    const p = pivotPoseD(t);
    const u = t / 2.4;
    if (u < 0.10) {
      // Hovering 22 mm above paper during initial approach
      return { T: [p.T[0] + 8, p.T[1] - 6, p.T[2] + 22], dDown: p.dDown };
    }
    if (u > 0.95) {
      // Lifting & sliding away at end of capture
      return { T: [p.T[0] - 18, p.T[1] + 14, p.T[2] + 16], dDown: p.dDown };
    }
    return p;
  };
  const pivHover = captureDualStreams(2.4, pivHoverPose);
  const calPiv = new StereoCalibrator({ cam1, cam2, penLengthMm: TRUE_L_MM });
  calPiv.solveExtrinsicsFromWave(wave30.s1, wave30.s2);
  const psHover = calPiv.solvePenLengthFromPivot(pivHover.s1, pivHover.s2, TRUE_L_MM);
  const pivHoverLenErr = Math.abs(psHover.Lu * TRUE_BASELINE_MM - TRUE_L_MM) / TRUE_L_MM;
  // Genuine bad pivot (nib continuously sliding 35 mm across desk) must still be rejected
  const badSlidePivot = captureDualStreams(2.4, (t) => {
    const p = pivotPoseD(t);
    const slide = 35 * (t / 2.4 - 0.5);
    return { T: [p.T[0] + slide, p.T[1], p.T[2]], dDown: p.dDown };
  });
  let badPivotRejected = false;
  try {
    calPiv.solvePenLengthFromPivot(badSlidePivot.s1, badSlidePivot.s2, TRUE_L_MM);
  } catch {
    badPivotRejected = true;
  }
  const gate20Pass = pivHoverLenErr < 0.03 && psHover.pivotRmsMm < 2.2 && badPivotRejected;

  // ── Gate 21: +38 ms Continuity Camera clock-jump 1D recovery (and cap-slide rejection) ──
  const JUMP_MS = 38.0;
  const jumpStreams = captureDualStreams(3.0, writeTruthD);
  const s2Jumped = jumpStreams.s2.map((s) => ({ ...s, t: s.t + JUMP_MS }));
  const recJump = recoverClockDrift1D(exactCalib, jumpStreams.s1, s2Jumped, null, 0);
  // Pure 7 px cap slide with zero clock jump must NOT be misclassified as clock drift
  const s2Slid = jumpStreams.s2.map((s) => ({ ...s, x: s.x + 7.0 * s.ux, y: s.y + 7.0 * s.uy }));
  const recSlide = recoverClockDrift1D(exactCalib, jumpStreams.s1, s2Slid, null, 0);
  const reconSnap = new StereoReconstructor(exactCalib);
  reconSnap.setClockDriftMs(recJump.dt0DriftMs);
  const snapSer = reconSnap.reconstructSeries(jumpStreams.s1, s2Jumped);
  let snapSq = 0, snapCnt = 0;
  for (let i = 4; i < snapSer.length - 4; i++) {
    const o = snapSer[i];
    const tr = writeTruthD((o.t - (TRUE_DT0_MS + recJump.dt0DriftMs)) / 1000);
    snapSq += (o.xMm - tr.N[0]) ** 2 + (o.yMm - tr.N[1]) ** 2;
    snapCnt++;
  }
  const snapXyRms = Math.sqrt(snapSq / Math.max(1, snapCnt));
  const gate21Pass =
    recJump.ok &&
    Math.abs(recJump.dt0DriftMs - JUMP_MS) < 1.2 &&
    recJump.medianMissMm < 0.7 &&
    recJump.baselineMissMm > 1.5 &&
    !recSlide.ok &&
    snapXyRms < 0.90;

  const extraChecks = [
    {
      name: 'radial distortion round-trip <1e-10',
      val: `normErr=${maxNormRoundTripErr.toExponential(2)} undistPx=${maxUndistPxErr.toExponential(2)} obsCap=${obsCapErrPx.toExponential(2)} scaleOk=${intrScaleOk}`,
      pass: gate12Pass,
    },
    {
      name: 'distorted stereo calib+IEKF k1=-0.15',
      val: `reproj=${extD.reprojPx.toFixed(2)}px XY=${distXyRms.toFixed(3)}mm Z=${distZRms.toFixed(3)}mm F1=${(distF1 * 100).toFixed(1)}% epiMax=${Math.max(epiDistMaxLineErr, epiDistMaxProbeErr).toFixed(2)}px`,
      pass: gate13Pass,
    },
    {
      name: 'online dt0Ms drift (+6ms & 2px bias)',
      val: `drift(+6ms)=${driftPlus6 >= 0 ? '+' : ''}${driftPlus6.toFixed(2)}ms | bias(2px)=${driftBias2px >= 0 ? '+' : ''}${driftBias2px.toFixed(3)}ms | reset=${driftAfterReset}`,
      pass: gate14Pass,
    },
    {
      name: '2.5° Cam2+Cam1 bump & slide check',
      val: `alg=${algMaxErr.toExponential(1)}mm | C2=${angErr2.toFixed(3)}°/${rec2.nibRmsMm.toFixed(3)}mm (${m2.inliers} inl) | C1=${angErr1.toFixed(3)}°/${rec1.nibRmsMm.toFixed(3)}mm (${m1.inliers} inl) | slide=${mSlide.medianShiftPx.toFixed(3)}px`,
      pass: gate15Pass,
    },
    {
      name: '8.0° SO(3) bump & drift preserve',
      val: `C2=${angErr2Big.toFixed(3)}°/${rec2Big.nibRmsMm.toFixed(3)}mm (${m2Big.inliers} inl) | C1=${angErr1Big.toFixed(3)}°/${rec1Big.nibRmsMm.toFixed(3)}mm (${m1Big.inliers} inl) | excl=${exclOk} | poseKeep=${posePreservedOk}`,
      pass: gate16Pass,
    },
    {
      name: '220ms Cam-2 hole Cam-1 RTS splice',
      val: `spliced=${splicedInHole.length} pts maxGap=${holeMaxGapMs.toFixed(1)}ms holeXY=${holeXyRmsMm.toFixed(3)}mm stereoXY=${holeStereoRmsMm.toFixed(3)}mm`,
      pass: gate17Pass,
    },
    {
      name: '30% hover-tails refineWithAllSteps',
      val: `sigmaZ=${plane30.sigmaZMm.toFixed(2)}mm zThresh=${plane30.zThreshMm.toFixed(2)}mm Z=${zRms30.toFixed(3)}mm F1=${(f1_30 * 100).toFixed(1)}%`,
      pass: gate18Pass,
    },
    {
      name: '0.7° page tilt +-1.95mm bz track',
      val: `+1.95:(XY=${tiltPlus.xyRms.toFixed(2)} Z=${tiltPlus.zRms.toFixed(2)} F1=${(tiltPlus.f1 * 100).toFixed(1)}% bz=${tiltPlus.liveLastBz.toFixed(2)}) -1.95:(XY=${tiltMinus.xyRms.toFixed(2)} Z=${tiltMinus.zRms.toFixed(2)} F1=${(tiltMinus.f1 * 100).toFixed(1)}% bz=${tiltMinus.liveLastBz.toFixed(2)})`,
      pass: gate19Pass,
    },
    {
      name: 'Step-2 pivot 15% hover IRLS trim',
      val: `lenErr=${(pivHoverLenErr * 100).toFixed(2)}% rms=${psHover.pivotRmsMm.toFixed(2)}mm badRej=${badPivotRejected}`,
      pass: gate20Pass,
    },
    {
      name: '+38ms clock-jump 1D recovery',
      val: `ok=${recJump.ok} dt=${recJump.dt0DriftMs.toFixed(2)}ms miss=${recJump.baselineMissMm.toFixed(2)}->${recJump.medianMissMm.toFixed(2)}mm slideRej=${!recSlide.ok} XY=${snapXyRms.toFixed(2)}mm`,
      pass: gate21Pass,
    },
  ];

  if (!quiet) {
    console.log('\n=== Optics, Distortion, Clock-Drift & Bump-Recovery Gates (12–21) ===');
    for (const c of extraChecks) {
      console.log(`  [${c.pass ? 'PASS' : 'FAIL'}] ${c.name.padEnd(36)} -> ${c.val}`);
    }
  }
  return { allPass: extraChecks.every((c) => c.pass), checks: extraChecks };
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

const extraRes = runOpticsDriftBumpSuite(false);

if (multiSeedMode) {
  console.log(`\nMULTI-SEED RESULT: ${passedSeeds} / ${SEEDS_TO_RUN.length} seeds passed ALL 11 gates!`);
  if (passedSeeds < SEEDS_TO_RUN.length || !extraRes.allPass) process.exit(1);
} else {
  if (passedSeeds === 0 || !extraRes.allPass) process.exit(1);
  console.log('ALL 21 STEREO 3D GATES PASSED!');
}
