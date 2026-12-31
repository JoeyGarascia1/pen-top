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
 *   --intrinsics f.json  optional camera intrinsics overrides: { "cam1": { "fovRatio"|"f", "cx", "cy", "k1", "k2", ... }, "cam2": { ... } }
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
import { StereoCalibrator, StereoReconstructor, makeIntrinsics, applyCameraBumpRotation } from '../js/stereo-engine.js';
import { PassageKinematicsRecorder } from '../js/kinematics.js';

const HERE = path.dirname(fileURLToPath(import.meta.url)), ROOT = path.resolve(HERE, '..');
const STEPS = ['wave', 'pivot', 'horiz', 'vert'];
const med = (a) => (a.length ? [...a].sort((x, y) => x - y)[a.length >> 1] : NaN);
const pct = (a, q) => (a.length ? [...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(q * a.length))] : NaN);
const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : 'n/a');

/** Saved rows [t, x, y, ux, uy, confidence] or [t] -> the stream the app works with. */
const toStream = (rows) => rows.map((r) => (r.length > 5 ? { t: r[0], x: r[1], y: r[2], ux: r[3], uy: r[4], valid: true, confidence: r[5], angleValid: true } : { t: r[0], x: 0, y: 0, ux: 0, uy: 1, valid: false, confidence: 0 }));

// Decodes a film to gray (as the tracker sees it) in one pass (capped at 256 MB RAM) and finds when it started on the page clock, with the method of check_sample.py.
const DECODER = `
import sys, json, math, numpy as np, cv2
sys.path.insert(0, sys.argv[1])
from check_sample import align, open_video, fix_monotonic_pts
film, job = sys.argv[2], json.loads(sys.stdin.read())
tt = np.array([r[0] for r in job["rows"]], float)
xy = np.array([r[1:3] if len(r) > 5 else [np.nan, np.nan] for r in job["rows"]], float).reshape(-1, 2)
cap, ct, fr, size = open_video(film), [], {}, None
fps = cap.get(cv2.CAP_PROP_FPS)
default_dt = (1000.0 / fps) if (math.isfinite(fps) and 10.0 <= fps <= 240.0) else 33.33
buf, buf_bytes, stride = [], 0, 1
BUF_LIMIT = 256 * 1024 * 1024
try:
    while True:
        ok, f = cap.read()
        if not ok: break
        i = len(ct)
        ct.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        size = (f.shape[1], f.shape[0])
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if i % stride == 0:
            fr[i] = g
            if len(fr) >= 120:
                stride *= 2
                fr = {k: v for k, v in fr.items() if k % stride == 0}
        if buf is not None:
            raw = g.tobytes()
            buf_bytes += len(raw)
            if buf_bytes <= BUF_LIMIT:
                buf.append(raw)
            else:
                buf = None
finally:
    cap.release()
if size is None or not ct:
    sys.exit("empty or unreadable video")
if len(fr) > 60:
    keys = sorted(fr)
    pick = {keys[int(idx)] for idx in np.linspace(0, len(keys) - 1, 60)}
    fr = {k: fr[k] for k in keys if k in pick}
ct_arr = fix_monotonic_pts(ct, default_dt_ms=default_dt)
call, event = job.get("call"), job.get("event")
if call is not None:
    lo, hi = call - 150, (max(event + 50, call + 400) if event is not None else call + 400)
elif len(tt):
    lo, hi = tt[0] - 1, tt[0] + 700
else:
    lo, hi = 0, 0
c = align(ct_arr, fr, tt, xy, lo, hi) if len(tt) > 20 else []
start = c[0][1] if c else (call or 0) + 40
print(json.dumps({"w": size[0], "h": size[1], "t": [round(float(v + start), 2) for v in ct_arr], "same": c[0][0] if c else None, "next": c[1][0] if len(c) > 1 else 0, "rms": c[0][3] if c else None}), flush=True)
if buf is not None:
    for raw in buf:
        sys.stdout.buffer.write(raw)
else:
    cap = open_video(film)
    try:
        while True:
            ok, f = cap.read()
            if not ok: break
            sys.stdout.buffer.write(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).tobytes())
    finally:
        cap.release()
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

let _sampleBuf = new Uint8Array(0);

/** The app's picture sampler, for a gray frame (1-channel direct gray crop, zero RGBA round-trip). */
function sampler(gray, W, H) {
  return ({ normX, normY, normW, normH, blindfoldRatio, maxW, maxH }) => {
    const x0 = Math.max(0, Math.floor(normX * W)), y0 = Math.max(0, Math.floor(normY * H));
    const sw = Math.min(W, Math.ceil((normX + normW) * W)) - x0, sh = Math.min(Math.floor(blindfoldRatio * H), Math.ceil((normY + normH) * H)) - y0;
    if (sw < 16 || sh < 20) return null;
    const k = Math.min(1, maxW / sw, maxH / sh), w = Math.max(16, Math.round(sw * k)), h = Math.max(20, Math.round(sh * k));
    const need = w * h;
    if (_sampleBuf.length < need) _sampleBuf = new Uint8Array(need);
    const data = _sampleBuf.subarray(0, need);
    if (w === sw && h === sh) {
      for (let y = 0; y < h; y++) {
        const srcOff = (y0 + y) * W + x0;
        data.set(gray.subarray(srcOff, srcOff + w), y * w);
      }
    } else {
      for (let y = 0; y < h; y++) {
        const fy = Math.max(0, Math.min(sh - 1.001, ((y + 0.5) * sh) / h - 0.5));
        const iy = fy | 0, b = fy - iy, rowBase = (y0 + iy) * W + x0, dstRow = y * w;
        for (let x = 0; x < w; x++) {
          const fx = Math.max(0, Math.min(sw - 1.001, ((x + 0.5) * sw) / w - 0.5));
          const ix = fx | 0, a = fx - ix, o = rowBase + ix;
          data[dstRow + x] = Math.round((gray[o] * (1 - a) + gray[o + 1] * a) * (1 - b) + (gray[o + W] * (1 - a) + gray[o + W + 1] * a) * b);
        }
      }
    }
    return { gray: data, width: w, height: h, srcX: x0, srcY: y0, srcW: sw, srcH: sh, hdW: W, hdH: H };
  };
}

/** The picture of the click, saved with the sample: { png: data URL, x0, y0, w, h } -> gray frame of full size. */
function lockPicture(lock) {
  const v = lock?.view;
  if (!v?.png || !lock.hdW) return null;
  const code = 'import sys,base64,numpy as np,cv2; im=cv2.imdecode(np.frombuffer(base64.b64decode(sys.stdin.read()),np.uint8),1); sys.stdout.buffer.write(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).tobytes())';
  const r = spawnSync(python, ['-c', code], { input: v.png.split(',')[1], maxBuffer: 1e8 });
  if (r.status !== 0 || r.stdout.length !== v.w * v.h) return null;
  const g = Buffer.alloc(lock.hdW * lock.hdH, 128);
  for (let y = 0; y < v.h; y++) r.stdout.copy(g, (v.y0 + y) * lock.hdW + v.x0, y * v.w, (y + 1) * v.w);
  return g;
}

const copyEnd = (e) => (e ? { ...e, T: e.T?.slice() } : null);

/** Immutable lock snapshot so carryLock across 30+ takes never mutates the initial anchor/end profile. */
function cloneLockSnapshot(tr) {
  return {
    ...tr,
    anchor: tr.anchor?.slice() ?? null,
    tpl: tr.anchor?.slice() ?? tr.tpl?.slice() ?? null,
    bank: tr.anchor ? [tr.anchor.slice()] : [],
    end: copyEnd(tr.end),
    endCosts: [],
    filters: undefined,
  };
}

/**
 * Puts a lock from an earlier film on the pen at the start of the next one. Between two films the pen came closer or moved away, so the
 * barrel width is tried in steps; the template is the one of the click, not the last look of the other film.
 * Returns the first-frame trackFrame result when the carried lock fits, or null otherwise.
 */
function carryLock(tr, snap, seed, t, bf, sample) {
  const was = cloneLockSnapshot(snap);
  const initEndOk = Boolean(was.useEnd && was.end && was.end.C >= 20);
  let best = null;
  let bestRes = null;
  for (const sv of [was.sv, 0.75, 0.85, 0.95, 1.05, 1.15, 1.3, 1.45]) {
    for (const f of tr.filters) f.reset();
    Object.assign(tr, was, {
      filters: tr.filters,
      x: seed.x, y: seed.y, th: seed.th ?? was.th ?? 0,
      vx: 0, vy: 0, vth: 0, sv,
      tpl: was.anchor.slice(),
      bank: [was.anchor.slice()],
      end: copyEnd(was.end),
      endCosts: [],
      endOk: initEndOk,
      trusted: false,
      blind: 0,
      okRun: 0,
      farHit: false,
      endMed: 0,
      lastEnd: null,
      lost: false,
      lostFrames: 0,
    });
    const res = tr.trackFrame(t, bf, sample, 384, 216);
    if (res?.detected && (!best || tr.lastScore > best.lastScore + 0.002)) {
      best = { ...tr, filters: undefined, tpl: tr.tpl.slice(), bank: tr.bank.map((b) => b.slice()), end: copyEnd(tr.end), endCosts: tr.endCosts.slice() };
      bestRes = res;
    }
  }
  if (best) {
    Object.assign(tr, best, { filters: tr.filters });
    for (const f of tr.filters) f.reset();
    const tSec = t / 1000, W = tr.hdW, H = tr.hdH;
    [(tr.x / W) * 384, (tr.y / H) * 216, tr.shaftUx, tr.shaftUy].forEach((v, i) => tr.filters[i].filter(v, tSec));
  } else {
    for (const f of tr.filters) f.reset();
    Object.assign(tr, was, { filters: tr.filters, end: copyEnd(was.end) });
  }
  return bestRes;
}

/** Tracks the films of one take (one or two cameras, interleaved in time as live) and returns { cam: rows }. */
async function trackTake(take, { root, meta, clicks, recon, keep = {} }) {
  const cams = [];
  if (recon) recon.resetState();
  let lastStereoMissMm = null;
  try {
    for (const [cam, c] of Object.entries(take.cams)) {
      if (!c.clip) throw new Error(`${cam} has no film`);
      const film = await openFilm(path.join(root, 'clips', c.clip), c), bf = meta[cam]?.blindfoldRatio ?? 0.9, lock = meta[cam]?.lock;
      const hand = clicks[c.clip], good = c.rows.filter((r) => r.length > 5);
      // start: the first film frame that has a saved position (or the frame given by hand)
      let at = hand ? hand[0] : film.t.findIndex((t) => good.some((r) => Math.abs(r[0] - t) < 6)), seed = hand ? { x: hand[1], y: hand[2] } : null;
      if (at < 0) { film.close(); throw new Error(`${cam}: the pen was never tracked in ${c.clip}; give its place with --clicks`); }
      if (!seed) { const r = good.find((q) => Math.abs(q[0] - film.t[at]) < 6); seed = { x: r[1], y: r[2], th: Math.atan2(r[3], r[4]) }; }
      // The same picture of the pen has to serve for all films of a calibration, or each film gets its own spot on the pen, up to 5 px apart
      let lockSnap = hand ? null : keep[cam], from = lockSnap ? 'same lock' : 'saved place';
      if (!lockSnap && !hand) {
        const pic = lockPicture(lock);
        const picTr = new PenPoseTracker();
        if (pic && picTr.lockAt(lock.normX, lock.normY, lock.blindfoldRatio ?? bf, sampler(pic, lock.hdW, lock.hdH))) {
          lockSnap = cloneLockSnapshot(picTr);
          from = 'click picture';
        }
      }
      cams.push({ cam, film, saved: c.rows, bf, tr: lockSnap ? new PenPoseTracker() : null, lockSnap, at, seed, from, k: 0, rows: [], last: null, clip: c.clip });
    }
    for (;;) {
      const c = cams.filter((q) => q.k < q.film.t.length).sort((a, b) => a.film.t[a.k] - b.film.t[b.k])[0];
      if (!c) break;
      const g = await c.film.next(), t = c.film.t[c.k], W = c.film.w, H = c.film.h, S = g && sampler(g, W, H);
      if (!g) { c.k = c.film.t.length; continue; }
      if (c.k < c.at) {
        c.rows.push([t]);
      } else {
        let r = null;
        const peer = cams.find((q) => q !== c)?.last;
        const prior =
          recon && peer && Math.abs(t - peer.t) < 150
            ? {
                epipolarPrior: recon.getEpipolarPrior(c.cam === 'cam1' ? 1 : 2, peer, c.bf, {
                  needProbes: (c.tr?.lostFrames ?? 0) > 0,
                }),
                stereoMissMm: lastStereoMissMm,
              }
            : undefined;
        if (c.k === c.at) {
          r = c.lockSnap ? carryLock(c.tr, c.lockSnap, c.seed, t, c.bf, S) : null;
          if (!r) {
            c.from = c.lockSnap ? 'saved place, the earlier lock did not fit' : 'saved place';
            c.tr = new PenPoseTracker();
            if (!c.tr.lockAt(c.seed.x / W, c.seed.y / H, c.bf, S)) throw new Error(`${c.cam}: no pen found at its saved place in ${c.clip}`);
            r = c.tr.trackFrame(t, c.bf, S, 384, 216, prior);
          }
        } else {
          r = c.tr.trackFrame(t, c.bf, S, 384, 216, prior);
        }
        if (r?.detected) {
          c.rows.push([t, r.isoRawTip.x * W, r.isoRawTip.y * W, r.rawShaftDown.x, r.rawShaftDown.y, r.confidence].map((v, i) => Number(v.toFixed(i === 0 || i > 4 ? 2 : i > 2 ? 5 : 3))));
          c.last = { t, x: r.isoRawTip.x * W, y: r.isoRawTip.y * W, ux: r.rawShaftDown.x, uy: r.rawShaftDown.y, valid: true, confidence: r.confidence };
        } else {
          c.rows.push([t]);
          c.last = null;
        }
        if (recon) {
          const samp = c.last || { t, x: 0, y: 0, ux: 0, uy: 1, valid: false, confidence: 0 };
          if (c.cam === 'cam1') recon.pushCam1(samp);
          else if (c.cam === 'cam2') recon.pushCam2(samp);
          const live = recon.reconstructLatest();
          if (live && Number.isFinite(live.missMm)) lastStereoMissMm = live.missMm;
        }
      }
      c.k++;
    }
  } finally {
    for (const q of cams) {
      try { q.film.close(); } catch {}
    }
  }
  for (const c of cams) {
    if (!keep[c.cam] && c.tr) keep[c.cam] = cloneLockSnapshot(c.tr);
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
      const a = f[j], b = f[j + 1], dt = b[0] - a[0];
      if (!(dt > 0) || dt > 70) continue;
      const u = (t - a[0]) / dt;
      if (u < 0 || u > 1) continue;
      dx.push(r[1] - a[1] - u * (b[1] - a[1])); dy.push(r[2] - a[2] - u * (b[2] - a[2]));
    }
    if (dx.length < 0.6 * s.length) return Infinity;
    const mx = med(dx), my = med(dy);
    return dx.reduce((q, v, i) => q + Math.min(5, Math.hypot(v - mx, dy[i] - my)), 0) / dx.length;
  };
  let best = 0, low = off(0);
  const start = low;
  for (let d = -80; d <= 80; d += 4) { const v = off(d); if (v < low) { low = v; best = d; } }
  const cBest = best;
  for (let d = Math.max(-80, cBest - 5); d <= Math.min(80, cBest + 5); d++) { const v = off(d); if (v < low) { low = v; best = d; } }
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
  if (fresh.length) {
    for (const s of saved) {
      if (s.length < 6) continue;
      while (j < fresh.length - 1 && Math.abs(fresh[j + 1][0] - s[0]) <= Math.abs(fresh[j][0] - s[0])) j++;
      const f = fresh[j];
      if (f.length > 5 && Math.abs(f[0] - s[0]) < 6) {
        d.push(Math.hypot(f[1] - s[1], f[2] - s[2]));
        let da = Math.atan2(f[3], f[4]) - Math.atan2(s[3], s[4]);
        if (da > Math.PI) da -= 2 * Math.PI;
        else if (da < -Math.PI) da += 2 * Math.PI;
        turn.push(Math.abs(da) * 57.2958);
      }
    }
  }
  const n = (a) => a.filter((r) => r.length > 5).length;
  return { med: med(d), p95: pct(d, 0.95), max: d.length ? Math.max(...d) : NaN, deg: med(turn), fresh: n(fresh), saved: n(saved) };
}

/** Calibration from raw streams, exactly as the wizard does it. */
function solveCalibration(rec, streams, intrinsicsOverride = null) {
  const buildCam = (w, h, defaultFov, saved, override) => {
    const base = saved ? makeIntrinsics(w, h, defaultFov, saved) : makeIntrinsics(w, h, defaultFov);
    if (!override) return base;
    const ov = makeIntrinsics(w, h, defaultFov, override);
    return {
      w,
      h,
      f: (Number.isFinite(override.fovRatio) && override.fovRatio > 0) || (Number.isFinite(override.f) && override.f > 0) ? ov.f : base.f,
      cx: Number.isFinite(override.cxRatio) || Number.isFinite(override.cx) ? ov.cx : base.cx,
      cy: Number.isFinite(override.cyRatio) || Number.isFinite(override.cy) ? ov.cy : base.cy,
      k1: Number.isFinite(override.k1) ? ov.k1 : base.k1,
      k2: Number.isFinite(override.k2) ? ov.k2 : base.k2,
    };
  };
  const cam1 = buildCam(rec.cam1.w, rec.cam1.h, 0.785, rec.cam1, intrinsicsOverride?.cam1);
  const cam2 = buildCam(rec.cam2.w, rec.cam2.h, 0.701, rec.cam2, intrinsicsOverride?.cam2);
  const cal = new StereoCalibrator({ cam1, cam2, penLengthMm: rec.penLengthMm });
  cal.solveExtrinsicsFromWave(...streams.wave);
  const slid = Math.max(...STEPS.slice(1).map((s) => cal.checkAgreementPx(...streams[s]) ?? 0));
  cal.solvePenLengthFromPivot(...streams.pivot, rec.penLengthMm);
  cal.solvePaperPlaneFromL(...streams.horiz, ...streams.vert);
  return { model: cal.getCalibrationModel(), slid };
}

const usedSteps = (rec) => STEPS.map((s) => rec?.steps?.filter((q) => q.step === s && q.result === 'ok' && q.take?.cams).pop());
const solved = new Map(), locks = new Map(); // calibration id -> { model, note } and -> the trackers locked in its films

const keepOf = (id) => locks.get(id) ?? locks.set(id, {}).get(id);

/** Recompute take worstMissMm (1-second sliding-window median, matching app.js:watchTracking) from reconstructed 3D series. */
function computeTakeWorstMissMm(seriesList) {
  const win = [];
  let worst = 0;
  let sawWindow = false;
  const all = [];
  for (const series of seriesList) {
    for (const s of series) {
      if (!s?.valid || s.fallback || !Number.isFinite(s.missMm)) continue;
      all.push(s.missMm);
      win.push([s.t, s.missMm]);
      while (win.length && s.t - win[0][0] > 1000) win.shift();
      if (win.length >= 20) {
        const m = med(win.map((q) => q[1]));
        if (m > worst) worst = m;
        sawWindow = true;
      }
    }
  }
  if (sawWindow) return Number(worst.toFixed(2));
  if (all.length) return Number(med(all).toFixed(2));
  return undefined;
}

function findClipsRoot(filePath) {
  let dir = path.dirname(path.resolve(filePath));
  for (;;) {
    if (fs.existsSync(path.join(dir, 'clips'))) return dir;
    const parent = path.dirname(dir);
    if (parent === dir) return ROOT;
    dir = parent;
  }
}

async function calibrationOf(S, opt, fallbackId) {
  const meta = S.captureMeta || {}, rec = meta.calibration, steps = usedSteps(rec);
  if (!rec || steps.some((s) => !s)) return { model: S.stereoCalib, note: 'kept (its raw steps are not in the sample)' };
  const cid = rec.id ?? fallbackId;
  if (solved.has(cid)) return solved.get(cid);
  const streams = {}, notes = [], fresh = new Map();
  // The pivot film first: there the pen is held as in writing, so the lock taken from it fits the other films best
  for (const s of opt.tracks ? steps : [steps[1], steps[0], steps[2], steps[3]]) {
    const rows = opt.tracks ? Object.fromEntries(['cam1', 'cam2'].map((c) => [c, { rows: s.take.cams[c].rows }])) : await trackTake(s.take, { ...opt.with(meta), keep: keepOf(cid) });
    if (!opt.tracks) for (const c of ['cam1', 'cam2']) { const q = compare(rows[c].rows, s.take.cams[c].rows); notes.push(`${s.step} ${c} ${fmt(q.med, 2)}/${fmt(q.p95, 1)} px`); }
    streams[s.step] = ['cam1', 'cam2'].map((c) => toStream(rows[c].rows));
    fresh.set(s, { ...s, take: { ...s.take, cams: Object.fromEntries(['cam1', 'cam2'].map((c) => [c, { ...s.take.cams[c], rows: rows[c].rows }])) } });
  }
  const { model, slid } = solveCalibration(rec, streams, opt.intrinsics);
  const out = { model, rec: { ...rec, cam1: model.cam1, cam2: model.cam2, steps: rec.steps.map((s) => fresh.get(s) ?? s) }, note: `${model.azimuthDeg.toFixed(1)} deg, ${model.reprojPx.toFixed(2)} px, pivot ${model.pivotRmsMm.toFixed(2)} mm, paper ${model.sigmaZMm.toFixed(2)} mm, delay ${model.dt0Ms.toFixed(1)} ms${slid >= 6 ? `, CAMERAS DISAGREE by ${slid.toFixed(0)} px after the wave` : ''} (was ${S.stereoCalib?.azimuthDeg?.toFixed(1)} deg, ${S.stereoCalib?.reprojPx?.toFixed(2)} px, ${S.stereoCalib?.dt0Ms?.toFixed(1)} ms)${notes.length ? `; new against saved track, median/95%: ${notes.join(', ')}` : ''}` };
  solved.set(cid, out);
  return out;
}

async function redo(file, opt) {
  const S = JSON.parse(fs.readFileSync(file)), meta = S.captureMeta || {}, takes = meta.takes || [];
  if (S.source !== 'stereo-3d' || !takes.length) throw new Error('not a two-camera line with saved takes');
  const baseName = path.basename(file);
  const { model: baseModel, note, rec } = await calibrationOf(S, opt, baseName);
  let model = baseModel;
  const solvedFromSteps = Boolean(rec);
  if (solvedFromSteps && Array.isArray(S.stereoCalib?.bumpRecoveries) && S.stereoCalib.bumpRecoveries.length > 0) {
    for (const b of S.stereoCalib.bumpRecoveries) {
      if ((b?.camIndex === 1 || b?.camIndex === 2) && Array.isArray(b.dR) && b.dR.length === 3) {
        model = applyCameraBumpRotation(model, b.camIndex, b.dR);
      }
    }
  }
  if (solvedFromSteps && Number.isFinite(S.stereoCalib?.dt0DriftMs) && S.stereoCalib.dt0DriftMs !== 0) {
    model = {
      ...model,
      dt0Ms: model.dt0Ms + S.stereoCalib.dt0DriftMs,
      dt0DriftMs: S.stereoCalib.dt0DriftMs,
    };
  }
  const recon = new StereoReconstructor(model), k = new PassageKinematicsRecorder(), say = [];
  k.setConfig({ autoLineWrap: false });
  const newTakes = [], segs = (S.stereoRawLines || []).map((l, i) => [...[l.cam1, l.cam2, (S.lines[i] || []).filter((p) => !p.gap)].map((a) => [a[0]?.t ?? Infinity, a[a.length - 1]?.t ?? -Infinity])]);
  const lockId = meta.calibration?.id ?? baseName;
  for (let ti = 0; ti < takes.length; ti++) {
    const take = takes[ti];
    const rows = opt.tracks ? Object.fromEntries(Object.entries(take.cams).map(([c, v]) => [c, { rows: v.rows }])) : await trackTake(take, { ...opt.with(meta), recon, keep: keepOf(lockId) });
    if (!opt.tracks) for (const c of ['cam1', 'cam2']) { const q = compare(rows[c].rows, take.cams[c].rows); say.push(`${c} ${fmt(q.med, 2)} px (95% ${fmt(q.p95, 1)}, worst ${fmt(q.max, 1)}), angle ${fmt(q.deg, 2)} deg, ${q.fresh} frames tracked, live ${q.saved}, from ${rows[c].from}${rows[c].late ? `, film start corrected by ${rows[c].late.toFixed(0)} ms` : ''}`); }
    const all = ['cam1', 'cam2'].map((c) => toStream(rows[c].rows));
    k.startRecording();
    // Preserve multi-line splits both within a take and across separate takes
    // (match by temporal overlap rather than strict +-50 ms containment because MediaRecorder
    // routinely starts its first encoded frame 60-350 ms after startRecording()).
    const c1Rows = rows.cam1.rows;
    const t0 = c1Rows.length ? c1Rows[0][0] : Infinity;
    const t1 = c1Rows.length ? c1Rows[c1Rows.length - 1][0] : -Infinity;
    const here = segs.length > 1 && c1Rows.length
      ? segs.filter(([a]) => {
          const dur = Math.max(1, a[1] - a[0]);
          const ov = Math.min(a[1], t1) - Math.max(a[0], t0);
          const mid = 0.5 * (a[0] + a[1]);
          return ov >= Math.min(120, 0.5 * dur) || (mid >= t0 - 450 && mid <= t1 + 450);
        })
      : [];
    if (ti > 0 && ((segs.length === takes.length && takes.length > 1) || (segs.length > takes.length && here.length >= 1))) {
      k.startNewLine();
    }
    // A line that the app cut out of a take was saved with 250 ms of raw frames on both sides: the sweep back to the next row is not writing
    const parts = here.length > 1 ? here.map(([a, b, own]) => [all[0].filter((s) => s.t >= a[0] - 1 && s.t <= a[1] + 1), all[1].filter((s) => s.t >= b[0] - 1 && s.t <= b[1] + 1), own[0] >= b[0] - 50 && own[1] <= b[1] + 50 ? own : null]) : [all];
    const takeSeries = [];
    parts.forEach(([a, b, own], i) => {
      if (i) k.startNewLine();
      const L = k.currentLine, series = recon.reconstructSeries(a, b).filter((s) => !own || (s.t >= own[0] - 20 && s.t <= own[1] + 20));
      takeSeries.push(series);
      if (series.length >= 4) k.replaceLineRangeWithStereoSeries(L, L.samples.length, series);
      (L._stereoSegments ??= []).push({ cam1: a, cam2: b });
    });
    k.stopRecording();
    const worstMissMm = computeTakeWorstMissMm(takeSeries);
    const updatedTake = {
      ...take,
      cams: Object.fromEntries(Object.entries(take.cams).map(([c, v]) => [c, { ...v, rows: rows[c].rows }])),
    };
    if (worstMissMm !== undefined) {
      updatedTake.worstMissMm = worstMissMm;
      updatedTake.offTrack = worstMissMm > 2.5;
    } else {
      delete updatedTake.worstMissMm;
      updatedTake.offTrack = false;
    }
    newTakes.push(updatedTake);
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
  const out = { ...S, lines, stereoRawLines: kept.map((l) => ({ cam1: pack(l._stereoSegments.flatMap((s) => s.cam1)), cam2: pack(l._stereoSegments.flatMap((s) => s.cam2)) })), stereoCalib: model, captureMeta: { ...meta, takes: newTakes, ...(rec ? { calibration: rec } : {}) }, retracked: { at: new Date().toISOString(), from: opt.tracks ? 'saved tracks' : 'films', original: baseName } };
  // rawLines are the one-camera view of the same line: rebuild them from Cam 1's actual normalized track
  if (S.rawLines?.length) {
    const w1 = Math.max(1, Number(model.cam1?.w || S.procW || 1280));
    out.rawLines = kept.map((l) =>
      l._stereoSegments.flatMap((seg) => seg.cam1).map((s) => (
        s.valid
          ? { tx: num(s.x / w1, 6), ty: num(s.y / w1, 6), ux: num(s.ux, 5), uy: num(s.uy, 5), av: true, t: num(s.t, 2), gap: false }
          : { tx: 0, ty: 0, ux: 0, uy: 1, av: false, t: num(s.t, 2), gap: true }
      ))
    );
  }
  fs.writeFileSync(path.join(opt.out, baseName), JSON.stringify(out));
  const medMissB = med(B.map((p) => p.missMm).filter(Number.isFinite));
  const medMissA = med(A.map((p) => p.missMm).filter(Number.isFinite));
  return { note, say, path: `path ${off.length ? `${fmt(med(off), 2)} mm from the saved one (95% ${fmt(pct(off, 0.95), 2)}), shifted ${fmt(Math.hypot(mx, my), 1)} mm` : 'has no common times with the saved one'}; cameras disagree ${fmt(medMissB, 2)} mm (was ${fmt(medMissA, 2)})` };
}

const args = process.argv.slice(2), opts = {}, files = [];
for (let i = 0; i < args.length; i++) { if (['--out', '--python', '--clicks', '--intrinsics'].includes(args[i])) opts[args[i].slice(2)] = args[++i]; else if (args[i].startsWith('--')) opts[args[i].slice(2)] = true; else files.push(args[i]); }
const dir = path.join(ROOT, 'ml/data/personal');
if (opts.all) files.push(...fs.readdirSync(dir).filter((f) => f.endsWith('.json')).sort().map((f) => path.join(dir, f)));
if (!files.length) { console.log('usage: node ml/retrack.mjs --all | sample.json ...  [--out folder] [--tracks] [--python path] [--clicks file.json] [--intrinsics file.json]'); process.exit(2); }
const out = path.resolve(opts.out || path.join(ROOT, 'ml/data/personal-retracked'));
if (files.some((f) => path.dirname(path.resolve(f)) === out)) { console.log('--out must not be the folder of the originals'); process.exit(2); }
fs.mkdirSync(out, { recursive: true });
if (!opts.tracks) python = findPython(opts.python);
const clicks = opts.clicks ? JSON.parse(fs.readFileSync(opts.clicks)) : {};
const intrinsics = opts.intrinsics ? JSON.parse(fs.readFileSync(opts.intrinsics, 'utf8')) : null;
let bad = 0, lastNote = '';
for (const f of files) {
  const root = findClipsRoot(f), opt = { out, tracks: Boolean(opts.tracks), intrinsics, with: (meta) => ({ root, meta, clicks }) };
  const t0 = Date.now();
  try {
    const r = await redo(f, opt);
    if (r.note !== lastNote) console.log(`calibration: ${(lastNote = r.note)}`);
    console.log(`OK   ${path.basename(f)}  ${r.path}${r.say.length ? `\n       ${r.say.join('\n       ')}` : ''}  [${((Date.now() - t0) / 1000).toFixed(0)} s]`);
  } catch (e) { bad++; console.log(`FAIL ${path.basename(f)}  ${e.message}`); }
}
console.log(`${files.length - bad} of ${files.length} samples written to ${out}`);
process.exit(bad ? 1 : 0);
