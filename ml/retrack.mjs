#!/usr/bin/env node
/**
 * Works a recorded two-camera line out again from its saved films, with the tracker, calibration and 3D code that are in js/ NOW.
 * Use it after any of those got better: the old recordings then profit too.
 *
 *   node ml/retrack.mjs --all                     every sample in ml/data/personal -> ml/data/personal-retracked/
 *   node ml/retrack.mjs path/to/sample.json ...   only these
 *   --out folder      where the new samples go (the originals and the films are never touched)
 *   --tracks          keep the saved tracks, redo only calibration and 3D path (seconds instead of minutes, needs no films)
 *   --python path     a Python with numpy and cv2 (default: python3, then /opt/anaconda3/bin/python3)
 *   --clicks f.json   where the pen top really is, for films whose saved track was wrong: { "film name": [frame, x px, y px], ... }
 *
 * Every film starts from the pen top's saved place in it. One lock serves all films of a calibration, so that they all follow the same
 * spot on the pen: the picture of the click when the sample holds one (captureMeta.camN.lock.view), else the start of the pivot film.
 * Prints how far the new tracks and paths lie from the saved ones. The new samples carry `retracked` and can be scored and trained on.
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { PenPoseTracker } from '../js/pen-pose-tracker.js';
import { StereoCalibrator, StereoReconstructor, makeIntrinsics } from '../js/stereo-engine.js';
import { PassageKinematicsRecorder } from '../js/kinematics.js';

const HERE = path.dirname(fileURLToPath(import.meta.url)), ROOT = path.resolve(HERE, '..');
const STEPS = ['wave', 'pivot', 'horiz', 'vert'];
const med = (a) => (a.length ? [...a].sort((x, y) => x - y)[a.length >> 1] : NaN);
const pct = (a, q) => (a.length ? [...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(q * a.length))] : NaN);

/** Saved rows [t, x, y, ux, uy, confidence] or [t] -> the stream the app works with. */
const toStream = (rows) => rows.map((r) => (r.length > 5 ? { t: r[0], x: r[1], y: r[2], ux: r[3], uy: r[4], valid: true, confidence: r[5], angleValid: true } : { t: r[0], x: 0, y: 0, ux: 0, uy: 1, valid: false, confidence: 0 }));

// Decodes a film to gray (as the tracker sees it) and finds when it started on the page clock, with the method of check_sample.py.
const DECODER = `
import sys, json, numpy as np, cv2
sys.path.insert(0, sys.argv[1])
from check_sample import read_clip, align
film, job = sys.argv[2], json.loads(sys.stdin.read())
tt = np.array([r[0] for r in job["rows"]], float)
xy = np.array([r[1:3] if len(r) > 5 else [np.nan, np.nan] for r in job["rows"]], float).reshape(-1, 2)
ct, size, _ = read_clip(film, keep=set())
call, event = job.get("call"), job.get("event")  # the first picture comes after start() was called (less the camera's delay) and before the start event
lo, hi = (call - 150, event + 5 if event else call + 400) if call else (tt[0] - 1, tt[0] + 700)
_, _, fr = read_clip(film, keep=set(range(0, len(ct), max(1, len(ct) // 60))))
c = align(ct, fr, tt, xy, lo, hi) if len(tt) > 20 else []
start = c[0][1] if c else (call or 0) + 40
print(json.dumps({"w": size[0], "h": size[1], "t": [round(float(v + start), 2) for v in ct], "same": c[0][0] if c else None, "next": c[1][0] if len(c) > 1 else 0, "rms": c[0][3] if c else None}), flush=True)
cap = cv2.VideoCapture(film)
while True:
    ok, f = cap.read()
    if not ok: break
    f = f.astype(np.uint16)
    sys.stdout.buffer.write(((29 * f[..., 0] + 150 * f[..., 1] + 77 * f[..., 2] + 128) >> 8).astype(np.uint8).tobytes())
`;

let python = null;
function findPython(asked) {
  for (const p of [asked, 'python3', '/opt/anaconda3/bin/python3'].filter(Boolean)) if (spawnSync(p, ['-c', 'import cv2, numpy']).status === 0) return p;
  throw new Error('no Python with numpy and cv2 found; give one with --python');
}

/** Opens a film: resolves to { w, h, t[], next() -> gray frame or null, close() }. */
async function openFilm(file, { rows, startCallMs: call, startMs: event }) {
  const p = spawn(python, ['-c', DECODER, HERE, file], { stdio: ['pipe', 'pipe', 'pipe'] });
  let err = '';
  p.stderr.on('data', (d) => (err += d));
  p.stdin.on('error', () => {});
  p.stdin.end(JSON.stringify({ rows, call, event }));
  const it = p.stdout[Symbol.asyncIterator]();
  let have = [], size = 0;
  const more = async () => { const r = await it.next(); if (r.done) return false; have.push(r.value); size += r.value.length; return true; };
  let nl = -1, head;
  while (nl < 0) { if (!(await more())) throw new Error(`cannot read ${path.basename(file)}: ${err.trim().split('\n').pop()}`); head = Buffer.concat(have); have = [head]; nl = head.indexOf(10); }
  const info = JSON.parse(head.subarray(0, nl).toString());
  have = [head.subarray(nl + 1)]; size = have[0].length;
  const need = info.w * info.h;
  return { ...info, close: () => p.kill(), next: async () => {
    while (size < need) if (!(await more())) return null;
    const all = have.length > 1 ? Buffer.concat(have) : have[0];
    have = [all.subarray(need)]; size -= need;
    return all.subarray(0, need);
  } };
}

/** The app's picture sampler, for a gray frame. */
function sampler(gray, W, H) {
  return ({ normX, normY, normW, normH, blindfoldRatio, maxW, maxH }) => {
    const x0 = Math.max(0, Math.floor(normX * W)), y0 = Math.max(0, Math.floor(normY * H));
    const sw = Math.min(W, Math.ceil((normX + normW) * W)) - x0, sh = Math.min(Math.floor(blindfoldRatio * H), Math.ceil((normY + normH) * H)) - y0;
    if (sw < 16 || sh < 20) return null;
    const k = Math.min(1, maxW / sw, maxH / sh), w = Math.max(16, Math.round(sw * k)), h = Math.max(20, Math.round(sh * k)), data = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let g;
      if (w === sw && h === sh) g = gray[(y0 + y) * W + x0 + x];
      else {
        const fx = Math.max(0, Math.min(sw - 1.001, ((x + 0.5) * sw) / w - 0.5)), fy = Math.max(0, Math.min(sh - 1.001, ((y + 0.5) * sh) / h - 0.5)), ix = fx | 0, iy = fy | 0, a = fx - ix, b = fy - iy, o = (y0 + iy) * W + x0 + ix;
        g = Math.round((gray[o] * (1 - a) + gray[o + 1] * a) * (1 - b) + (gray[o + W] * (1 - a) + gray[o + W + 1] * a) * b);
      }
      const p = (y * w + x) * 4;
      data[p] = data[p + 1] = data[p + 2] = g; data[p + 3] = 255;
    }
    return { imageData: { data, width: w, height: h }, srcX: x0, srcY: y0, srcW: sw, srcH: sh, hdW: W, hdH: H };
  };
}

/** The picture of the click, saved with the sample: { png: data URL, x0, y0, w, h } -> gray frame of full size. */
function lockPicture(lock) {
  const v = lock?.view;
  if (!v?.png || !lock.hdW) return null;
  const code = 'import sys,base64,numpy as np,cv2; im=cv2.imdecode(np.frombuffer(base64.b64decode(sys.stdin.read()),np.uint8),1).astype(np.uint16); sys.stdout.buffer.write(((29*im[...,0]+150*im[...,1]+77*im[...,2]+128)>>8).astype(np.uint8).tobytes())';
  const r = spawnSync(python, ['-c', code], { input: v.png.split(',')[1], maxBuffer: 1e8 });
  if (r.status !== 0 || r.stdout.length !== v.w * v.h) return null;
  const g = Buffer.alloc(lock.hdW * lock.hdH, 128);
  for (let y = 0; y < v.h; y++) r.stdout.copy(g, (v.y0 + y) * lock.hdW + v.x0, y * v.w, (y + 1) * v.w);
  return g;
}

/**
 * Puts a lock from an earlier film on the pen at the start of the next one. Between two films the pen came closer or moved away, so the
 * barrel width is tried in steps; the template is the one of the click, not the last look of the other film.
 */
function carryLock(tr, seed, t, bf, sample) {
  const was = { ...tr };
  let best = null;
  for (const sv of [was.sv, 0.75, 0.85, 0.95, 1.05, 1.15, 1.3, 1.45]) {
    Object.assign(tr, was, { x: seed.x, y: seed.y, th: seed.th, vx: 0, vy: 0, vth: 0, sv, tpl: was.anchor.slice(), bank: [was.anchor], endCosts: [], lost: false, lostFrames: 0 });
    if (tr.trackFrame(t, bf, sample, 384, 216)?.detected && (!best || tr.lastScore > best.lastScore + 0.002)) best = { ...tr };
  }
  Object.assign(tr, best || was);
  return Boolean(best);
}

/** Tracks the films of one take (one or two cameras, interleaved in time as live) and returns { cam: rows }. */
async function trackTake(take, { root, meta, clicks, recon, keep = {} }) {
  const cams = [];
  for (const [cam, c] of Object.entries(take.cams)) {
    if (!c.clip) throw new Error(`${cam} has no film`);
    const film = await openFilm(path.join(root, 'clips', c.clip), c), bf = meta[cam]?.blindfoldRatio ?? 0.9, lock = meta[cam]?.lock;
    const hand = clicks[c.clip], good = c.rows.filter((r) => r.length > 5);
    // start: the first film frame that has a saved position (or the frame given by hand)
    let at = hand ? hand[0] : film.t.findIndex((t) => good.some((r) => Math.abs(r[0] - t) < 6)), seed = hand ? { x: hand[1], y: hand[2] } : null;
    if (at < 0) { film.close(); throw new Error(`${cam}: the pen was never tracked in ${c.clip}; give its place with --clicks`); }
    if (!seed) { const r = good.find((q) => Math.abs(q[0] - film.t[at]) < 6); seed = { x: r[1], y: r[2], th: Math.atan2(r[3], r[4]) }; }
    // The same picture of the pen has to serve for all films of a calibration, or each film gets its own spot on the pen, up to 5 px apart
    let tr = hand ? null : keep[cam], from = tr ? 'same lock' : 'saved place';
    if (!tr && !hand) {
      const pic = lockPicture(lock);
      if (pic && (tr = new PenPoseTracker()).lockAt(lock.normX, lock.normY, lock.blindfoldRatio ?? bf, sampler(pic, lock.hdW, lock.hdH))) from = 'click picture';
      else tr = null;
    }
    cams.push({ cam, film, saved: c.rows, bf, tr, at, seed, from, k: 0, rows: [], last: null, clip: c.clip });
  }
  for (;;) {
    const c = cams.filter((q) => q.k < q.film.t.length).sort((a, b) => a.film.t[a.k] - b.film.t[b.k])[0];
    if (!c) break;
    const g = await c.film.next(), t = c.film.t[c.k], W = c.film.w, H = c.film.h, S = g && sampler(g, W, H);
    if (!g) { c.k = c.film.t.length; continue; }
    if (c.k < c.at) c.rows.push([t]);
    else {
      if (c.k === c.at && !(c.tr && carryLock(c.tr, c.seed, t, c.bf, S))) {
        c.from = c.tr ? 'saved place, the earlier lock did not fit' : 'saved place';
        c.tr = new PenPoseTracker();
        if (!c.tr.lockAt(c.seed.x / W, c.seed.y / H, c.bf, S)) { cams.forEach((q) => q.film.close()); throw new Error(`${c.cam}: no pen found at its saved place in ${c.clip}`); }
      }
      const peer = cams.find((q) => q !== c)?.last;
      const prior = recon && peer ? { epipolarPrior: recon.getEpipolarPrior(c.cam === 'cam1' ? 1 : 2, peer, c.bf), stereoMissMm: null } : undefined;
      const r = c.tr.trackFrame(t, c.bf, S, 384, 216, prior);
      if (r?.detected) {
        c.rows.push([t, r.isoRawTip.x * W, r.isoRawTip.y * W, r.rawShaftDown.x, r.rawShaftDown.y, r.confidence].map((v, i) => Number(v.toFixed(i === 0 || i > 4 ? 2 : i > 2 ? 5 : 3))));
        c.last = { t, x: r.isoRawTip.x * W, y: r.isoRawTip.y * W, ux: r.rawShaftDown.x, uy: r.rawShaftDown.y, valid: true, confidence: r.confidence };
      } else { c.rows.push([t]); c.last = null; }
    }
    c.k++;
  }
  for (const c of cams) {
    keep[c.cam] ??= c.tr;
    const late = filmShift(c.rows, c.saved);
    if (late) c.rows.forEach((r) => (r[0] = Number((r[0] + late).toFixed(2))));
    c.late = late;
  }
  return Object.fromEntries(cams.map((c) => [c.cam, { rows: c.rows, from: c.from, late: c.late }]));
}

/**
 * The pictures alone tell the start of a film only to a frame or so (16 to 33 ms, 2 px of a moving pen). The two tracks of the same movement
 * tell it exactly: the ms to add to the new times so that the new track lies on the saved one. 0 when the pen hardly moved.
 */
function filmShift(rows, saved) {
  const f = rows.filter((r) => r.length > 5), s = saved.filter((r) => r.length > 5);
  if (f.length < 20 || s.length < 20) return 0;
  const off = (shift) => {
    const dx = [], dy = [];
    let j = 0;
    for (const r of s) {
      const t = r[0] - shift;
      while (j < f.length - 2 && f[j + 1][0] < t) j++;
      const a = f[j], b = f[j + 1], u = (t - a[0]) / (b[0] - a[0]);
      if (u < 0 || u > 1 || b[0] - a[0] > 70) continue;
      dx.push(r[1] - a[1] - u * (b[1] - a[1])); dy.push(r[2] - a[2] - u * (b[2] - a[2]));
    }
    if (dx.length < 0.6 * s.length) return Infinity;
    const mx = med(dx), my = med(dy);
    return dx.reduce((q, v, i) => q + Math.min(5, Math.hypot(v - mx, dy[i] - my)), 0) / dx.length;
  };
  let best = 0, low = off(0);
  const start = low;
  for (let d = -80; d <= 80; d++) { const v = off(d); if (v < low) { low = v; best = d; } }
  if (!(low < start - 0.1)) return 0;
  // both tracks come from the same frames: settle on the shift that makes their times equal
  const gaps = [];
  let j = 0;
  for (const r of s) { while (j < f.length - 1 && Math.abs(f[j + 1][0] + best - r[0]) <= Math.abs(f[j][0] + best - r[0])) j++; gaps.push(r[0] - f[j][0] - best); }
  const rest = med(gaps);
  return best + (Math.abs(rest) < 9 ? rest : 0);
}

/** New rows against saved rows of the same frames: px apart, and how many frames each one has. */
function compare(fresh, saved) {
  const d = [], turn = [];
  let j = 0;
  for (const s of saved) {
    if (s.length < 6) continue;
    while (j < fresh.length - 1 && Math.abs(fresh[j + 1][0] - s[0]) <= Math.abs(fresh[j][0] - s[0])) j++;
    const f = fresh[j];
    if (f.length > 5 && Math.abs(f[0] - s[0]) < 6) { d.push(Math.hypot(f[1] - s[1], f[2] - s[2])); turn.push(Math.abs(Math.atan2(f[3], f[4]) - Math.atan2(s[3], s[4])) * 57.2958); }
  }
  const n = (a) => a.filter((r) => r.length > 5).length;
  return { med: med(d), p95: pct(d, 0.95), max: Math.max(...d), deg: med(turn), fresh: n(fresh), saved: n(saved) };
}

/** Calibration from raw streams, exactly as the wizard does it. */
function solveCalibration(rec, streams) {
  const f = (w, h, k, saved) => (saved?.f ? { ...makeIntrinsics(w, h, k), f: saved.f } : makeIntrinsics(w, h, k));
  const cal = new StereoCalibrator({ cam1: f(rec.cam1.w, rec.cam1.h, 0.785, rec.cam1), cam2: f(rec.cam2.w, rec.cam2.h, 0.701, rec.cam2), penLengthMm: rec.penLengthMm });
  cal.solveExtrinsicsFromWave(...streams.wave);
  const slid = Math.max(...STEPS.slice(1).map((s) => cal.checkAgreementPx(...streams[s]) ?? 0));
  cal.solvePenLengthFromPivot(...streams.pivot, rec.penLengthMm);
  cal.solvePaperPlaneFromL(...streams.horiz, ...streams.vert);
  return { model: cal.getCalibrationModel(), slid };
}

const usedSteps = (rec) => STEPS.map((s) => rec?.steps?.filter((q) => q.step === s && q.result === 'ok' && q.take?.cams).pop());
const solved = new Map(), locks = new Map(); // calibration id -> { model, note } and -> the trackers locked in its films

const keepOf = (id) => locks.get(id) ?? locks.set(id, {}).get(id);

async function calibrationOf(S, opt) {
  const meta = S.captureMeta || {}, rec = meta.calibration, steps = usedSteps(rec);
  if (!rec || steps.some((s) => !s)) return { model: S.stereoCalib, note: 'kept (its raw steps are not in the sample)' };
  if (solved.has(rec.id)) return solved.get(rec.id);
  const streams = {}, notes = [], fresh = new Map();
  // The pivot film first: there the pen is held as in writing, so the lock taken from it fits the other films best
  for (const s of opt.tracks ? steps : [steps[1], steps[0], steps[2], steps[3]]) {
    const rows = opt.tracks ? Object.fromEntries(['cam1', 'cam2'].map((c) => [c, { rows: s.take.cams[c].rows }])) : await trackTake(s.take, { ...opt.with(meta), keep: keepOf(rec.id) });
    if (!opt.tracks) for (const c of ['cam1', 'cam2']) { const q = compare(rows[c].rows, s.take.cams[c].rows); notes.push(`${s.step} ${c} ${q.med.toFixed(2)}/${q.p95.toFixed(1)} px`); }
    streams[s.step] = ['cam1', 'cam2'].map((c) => toStream(rows[c].rows));
    fresh.set(s, { ...s, take: { ...s.take, cams: Object.fromEntries(['cam1', 'cam2'].map((c) => [c, { ...s.take.cams[c], rows: rows[c].rows }])) } });
  }
  const { model, slid } = solveCalibration(rec, streams);
  const out = { model, rec: { ...rec, steps: rec.steps.map((s) => fresh.get(s) ?? s) }, note: `${model.azimuthDeg.toFixed(1)} deg, ${model.reprojPx.toFixed(2)} px, pivot ${model.pivotRmsMm.toFixed(2)} mm, paper ${model.sigmaZMm.toFixed(2)} mm, delay ${model.dt0Ms.toFixed(1)} ms${slid >= 6 ? `, CAMERAS DISAGREE by ${slid.toFixed(0)} px after the wave` : ''} (was ${S.stereoCalib?.azimuthDeg?.toFixed(1)} deg, ${S.stereoCalib?.reprojPx?.toFixed(2)} px, ${S.stereoCalib?.dt0Ms?.toFixed(1)} ms)${notes.length ? `; new against saved track, median/95%: ${notes.join(', ')}` : ''}` };
  solved.set(rec.id, out);
  return out;
}

async function redo(file, opt) {
  const S = JSON.parse(fs.readFileSync(file)), meta = S.captureMeta || {}, takes = meta.takes || [];
  if (S.source !== 'stereo-3d' || !takes.length) throw new Error('not a two-camera line with saved takes');
  const { model, note, rec } = await calibrationOf(S, opt), recon = new StereoReconstructor(model), k = new PassageKinematicsRecorder(), say = [];
  const newTakes = [], segs = (S.stereoRawLines || []).map((l) => [l.cam1, l.cam2].map((a) => [a[0]?.t ?? Infinity, a[a.length - 1]?.t ?? -Infinity]));
  for (const take of takes) {
    const rows = opt.tracks ? Object.fromEntries(Object.entries(take.cams).map(([c, v]) => [c, { rows: v.rows }])) : await trackTake(take, { ...opt.with(meta), recon, keep: keepOf(meta.calibration?.id) });
    if (!opt.tracks) for (const c of ['cam1', 'cam2']) { const q = compare(rows[c].rows, take.cams[c].rows); say.push(`${c} ${q.med.toFixed(2)} px (95% ${q.p95.toFixed(1)}, worst ${q.max.toFixed(1)}), angle ${q.deg.toFixed(2)} deg, ${q.fresh} frames tracked, live ${q.saved}, from ${rows[c].from}${rows[c].late ? `, film start corrected by ${rows[c].late.toFixed(0)} ms` : ''}`); }
    const all = ['cam1', 'cam2'].map((c) => toStream(rows[c].rows));
    k.startRecording();
    // "New Line" pressed inside a take: cut where the saved lines were cut
    const here = segs.length > takes.length ? segs.filter(([a]) => a[0] >= rows.cam1.rows[0][0] - 50 && a[1] <= rows.cam1.rows[rows.cam1.rows.length - 1][0] + 50) : [];
    const parts = here.length > 1 ? here.map(([a, b]) => [all[0].filter((s) => s.t >= a[0] - 1 && s.t <= a[1] + 1), all[1].filter((s) => s.t >= b[0] - 1 && s.t <= b[1] + 1)]) : [all];
    parts.forEach(([a, b], i) => {
      if (i) k.startNewLine();
      const L = k.currentLine, series = recon.reconstructSeries(a, b);
      if (series.length >= 4) k.replaceLineRangeWithStereoSeries(L, L.samples.length, series);
      (L._stereoSegments ??= []).push({ cam1: a, cam2: b });
    });
    k.stopRecording();
    newTakes.push({ ...take, cams: Object.fromEntries(Object.entries(take.cams).map(([c, v]) => [c, { ...v, rows: rows[c].rows }])) });
  }
  const num = (v, d) => Number(v.toFixed(d)), pack = (arr) => arr.map((s) => ({ t: s.t, x: num(s.x, 3), y: num(s.y, 3), ux: num(s.ux, 6), uy: num(s.uy, 6), v: s.valid ? 1 : 0, c: Math.round(s.confidence) }));
  const kept = k.lines.filter((l) => l.samples.length >= 6), lines = kept.map((l) => k.getProcessedLinePoints(l, 'projected', { forNeural: true, ignoreCalibration: false }).map((p) => ({
    x: num(p.x, 7), y: num(p.y, 7), ux: 0, uy: 1, t: num(p.t, 2), penDown: Boolean(p.penDown), gap: Boolean(p.gap),
    ...(Number.isFinite(p.xMm) ? { xMm: num(p.xMm, 4), yMm: num(p.yMm, 4), zMm: num(p.zMm ?? 0, 4), zValid: Boolean(p.zValid), ...(Number.isFinite(p.dxPage) ? { dxPage: num(p.dxPage, 6), dyPage: num(p.dyPage, 6), dzPage: num(p.dzPage, 6) } : {}), ...(Number.isFinite(p.missMm) ? { missMm: num(p.missMm, 3) } : {}) } : {}),
  })));
  if (!lines.length) throw new Error('no path came out');
  const flat = (ls) => ls.flat().filter((p) => !p.gap && Number.isFinite(p.xMm)), A = flat(S.lines), B = flat(lines), d = [];
  let j = 0;
  for (const a of A) { while (j < B.length - 1 && Math.abs(B[j + 1].t - a.t) <= Math.abs(B[j].t - a.t)) j++; if (B[j] && Math.abs(B[j].t - a.t) < 6) d.push([B[j].xMm - a.xMm, B[j].yMm - a.yMm]); }
  const mx = med(d.map((v) => v[0])), my = med(d.map((v) => v[1])), off = d.map((v) => Math.hypot(v[0] - mx, v[1] - my));
  const out = { ...S, lines, stereoRawLines: kept.map((l) => ({ cam1: pack(l._stereoSegments.flatMap((s) => s.cam1)), cam2: pack(l._stereoSegments.flatMap((s) => s.cam2)) })), stereoCalib: model, captureMeta: { ...meta, takes: newTakes, ...(rec ? { calibration: rec } : {}) }, retracked: { at: new Date().toISOString(), from: opt.tracks ? 'saved tracks' : 'films', original: path.basename(file) } };
  // rawLines are the one-camera view of the same line: rebuild them from camera 1
  if (S.rawLines?.length) out.rawLines = lines.map((l) => l.map((p) => ({ tx: num(p.x, 7), ty: num(p.y, 7), ux: 0, uy: 1, av: false, t: p.t, gap: p.gap })));
  fs.writeFileSync(path.join(opt.out, path.basename(file)), JSON.stringify(out));
  return { note, say, path: `path ${off.length ? `${med(off).toFixed(2)} mm from the saved one (95% ${pct(off, 0.95).toFixed(2)}), shifted ${Math.hypot(mx, my).toFixed(1)} mm` : 'has no common times with the saved one'}; cameras disagree ${med(B.map((p) => p.missMm)).toFixed(2)} mm (was ${med(A.map((p) => p.missMm)).toFixed(2)})` };
}

const args = process.argv.slice(2), opts = {}, files = [];
for (let i = 0; i < args.length; i++) { if (['--out', '--python', '--clicks'].includes(args[i])) opts[args[i].slice(2)] = args[++i]; else if (args[i].startsWith('--')) opts[args[i].slice(2)] = true; else files.push(args[i]); }
const dir = path.join(ROOT, 'ml/data/personal');
if (opts.all) files.push(...fs.readdirSync(dir).filter((f) => f.endsWith('.json')).sort().map((f) => path.join(dir, f)));
if (!files.length) { console.log('usage: node ml/retrack.mjs --all | sample.json ...  [--out folder] [--tracks] [--python path] [--clicks file.json]'); process.exit(2); }
const out = path.resolve(opts.out || path.join(ROOT, 'ml/data/personal-retracked'));
if (files.some((f) => path.dirname(path.resolve(f)) === out)) { console.log('--out must not be the folder of the originals'); process.exit(2); }
fs.mkdirSync(out, { recursive: true });
if (!opts.tracks) python = findPython(opts.python);
const clicks = opts.clicks ? JSON.parse(fs.readFileSync(opts.clicks)) : {};
let bad = 0, lastNote = '';
for (const f of files) {
  const root = path.resolve(path.dirname(path.resolve(f)), '../../..'), opt = { out, tracks: Boolean(opts.tracks), with: (meta) => ({ root, meta, clicks }) };
  const t0 = Date.now();
  try {
    const r = await redo(f, opt);
    if (r.note !== lastNote) console.log(`calibration: ${(lastNote = r.note)}`);
    console.log(`OK   ${path.basename(f)}  ${r.path}${r.say.length ? `\n       ${r.say.join('\n       ')}` : ''}  [${((Date.now() - t0) / 1000).toFixed(0)} s]`);
  } catch (e) { bad++; console.log(`FAIL ${path.basename(f)}  ${e.message}`); }
}
console.log(`${files.length - bad} of ${files.length} samples written to ${out}`);
process.exit(bad ? 1 : 0);
