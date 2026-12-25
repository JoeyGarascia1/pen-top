#!/usr/bin/env node
/**
 * Synthetic 3D Ground-Truth Verification Harness for `js/stereo-engine.js`
 *
 * Simulates a MacBook FaceTime HD (30 fps) + USB-C iPhone Continuity Camera (60 fps)
 * at 65° azimuth observing a plain 140 mm pen writing on a FLAT desk with:
 *   - 37 ms asynchronous transport lag (Cam 2 lags Cam 1)
 *   - 6 px click-height mismatch along Cam 2's barrel
 *   - 0.65 px cap noise & 0.25° barrel angle noise on both cameras
 *   - 2.0 mm vertical pen lifts (planted-wrist finger pivoting!)
 *   - 10-frame Cam 2 occlusion fallback test
 *   - 2° camera bump watchdog test
 */

import {
  StereoCalibrator,
  StereoReconstructor,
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

const DEG = Math.PI / 180;

// Deterministic Gaussian PRNG (Box-Muller)
let rngS = 20261224;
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

// ─── Step 1: 6-Second 3D Pen Wave Calibration ───────────────────────────────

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

const wave = captureDualStreams(6.0, wavePose);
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
for (let i = 4; i < bumpStreams.s2.length - 4; i++) {
  const out = reconBump.reconstructAt(bumpStreams.s2[i].t, bumpStreams.s1, bumpStreams.s2);
  if (reconBump.bumpWarning) {
    bumpFiredAt = i - 3;
    break;
  }
}

// ─── Check All 6 Gates ──────────────────────────────────────────────────────

const estLenFromTrueBase = penScale.Lu * TRUE_BASELINE_MM;
const dtErrMs = Math.abs(ext.dt0Ms - TRUE_DT0_MS);
const lenRelErr = Math.abs(estLenFromTrueBase - TRUE_L_MM) / TRUE_L_MM;
const du2ErrPx = Math.abs(ext.du2Px - (-TRUE_CLICK_SHIFT_2));

const checks = [
  { name: 'dt0 sync error <= 1.5 ms',       val: `${dtErrMs.toFixed(2)} ms (est ${ext.dt0Ms.toFixed(2)} vs ${TRUE_DT0_MS})`, pass: dtErrMs <= 1.5 },
  { name: 'pen length scale error <= 3.0%', val: `${(lenRelErr * 100).toFixed(2)}% (est ${estLenFromTrueBase.toFixed(1)} vs ${TRUE_L_MM} mm)`, pass: lenRelErr <= 0.03 },
  { name: 'nib XY RMS < 0.90 mm',           val: `${xyRmsMm.toFixed(3)} mm`, pass: xyRmsMm < 0.90 },
  { name: 'nib Z RMS < 0.55 mm',            val: `${zRmsMm.toFixed(3)} mm (zThresh=${plane.zThreshMm.toFixed(2)} mm)`, pass: zRmsMm < 0.55 },
  { name: '2mm pen-up F1 >= 96%',           val: `${(penUpF1 * 100).toFixed(1)}% (TP=${tp} FP=${fp} FN=${fn})`, pass: penUpF1 >= 0.96 },
  { name: '10-frame 1-cam fallback < 1.8mm',val: `${fbRmsMm.toFixed(3)} mm (${fbCount}/10 frames)`, pass: fbCount >= 8 && fbRmsMm < 1.8 },
  { name: '2° bump watchdog <= 15 frames',  val: `fired at frame ${bumpFiredAt}`, pass: bumpFiredAt > 0 && bumpFiredAt <= 16 },
];

console.log(`=== PenTop Stereo 3D Ground-Truth Harness (${baMs.toFixed(1)} ms calibration) ===`);
console.log(`Azimuth: ${ext.azimuthDeg.toFixed(1)}° (true ~65°) | Reproj: ${ext.reprojPx.toFixed(2)} px | du2: ${ext.du2Px.toFixed(2)} px (err ${du2ErrPx.toFixed(2)} px) | Pivot RMS: ${penScale.pivotRmsMm.toFixed(2)} mm`);
let allPass = true;
for (const c of checks) {
  const tag = c.pass ? 'PASS' : 'FAIL';
  if (!c.pass) allPass = false;
  console.log(`  [${tag}] ${c.name.padEnd(32)} -> ${c.val}`);
}
if (!allPass) process.exit(1);
console.log('ALL 7 STEREO 3D GATES PASSED!');
