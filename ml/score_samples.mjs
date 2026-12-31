#!/usr/bin/env node
/**
 * PenTop: score saved prompt-deck samples with the browser's own code (kinematics, features, ONNX WASM, beam search).
 *
 *   node score_samples.mjs [samplesDir] [--app <project root>] [--resolve] [--last] [--takes] [--only <text part>]
 *                          [--day YYYY-MM-DD] [--session <id>] [--compare prev.json] [--include-slipped]
 *                          [--decoder-mono '<json>'] [--decoder-stereo '<json>'] [--deep] [--json out.json] [--dump lp.json] [--quiet]
 *
 * samplesDir       default <app>/ml/data/personal      --app  default: the folder above this file that holds js/ and models/
 * --resolve        rebuild the two-camera path from the raw streams + saved calibration (use after a stereo-engine fix)
 * --last           if a sentence was saved more than once, score only the last take (default: score every take and say so)
 * --takes          also read all takes of the same sentence TOGETHER: one text that fits every take best
 * --day / --session filter to one calendar day or calibration session (e.g. a second-day held-out test set)
 * --compare        paired diff against a previous `--json` output on the exact same files (with session-grouped CIs)
 * Readings:  1cam = v4r on camera 1    2cam = v6-stereo on both cameras    both = both models together, as the app reads a two-camera line.
 *            Letter-sheet rows and slipped (offTrack) takes are skipped automatically (use ml/letter_test.py for letter sheets).
 * Reads files only: nothing is uploaded, changed or trained.
 */
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
const flag = (n) => { const i = args.indexOf(n); if (i < 0) return false; args.splice(i, 1); return true; };
const opt = (n, d) => { const i = args.indexOf(n); if (i < 0) return d; const v = args[i + 1]; args.splice(i, 2); return v; };
const findApp = () => { for (let d = import.meta.dirname; d !== path.dirname(d); d = path.dirname(d)) if (fs.existsSync(d + '/js/neural-worker.js')) return d; return path.join(import.meta.dirname, 'app'); };
const APP = path.resolve(opt('--app', findApp()));
const over = { mono: JSON.parse(opt('--decoder-mono', '{}')), stereo: JSON.parse(opt('--decoder-stereo', '{}')) };
const RESOLVE = flag('--resolve'), LAST = flag('--last'), TAKES = flag('--takes'), QUIET = flag('--quiet'), DEEP = flag('--deep'), INCLUDE_SLIPPED = flag('--include-slipped');
const only = opt('--only', ''), filterDay = opt('--day', ''), filterSession = opt('--session', ''), comparePath = opt('--compare', ''), jsonOut = opt('--json', ''), dumpOut = opt('--dump', '');
const DIR = path.resolve(args[0] || APP + '/ml/data/personal');
const url = (p) => pathToFileURL(path.join(APP, p)).href;

// ── The browser, as far as PenTop's own files need it ──
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.fetch = async (u) => {
  const f = String(u).startsWith('file:') ? new URL(u).pathname : path.join(APP, String(u));
  if (!fs.existsSync(f)) return new Response('', { status: 404 });
  let b = fs.readFileSync(f);
  if (f.endsWith('-meta.json')) {
    const m = JSON.parse(b);
    const isStereo = /stereo/.test(f);
    m.decoder = { ...(m.decoder || {}), ...over[isStereo ? 'stereo' : 'mono'] };
    if (isStereo && m.both && typeof m.both === 'object' && Object.keys(over.stereo).length) {
      m.both = { ...m.both, ...over.stereo };
    }
    b = Buffer.from(JSON.stringify(m));
  }
  return new Response(b, { status: 200 });
};
const readings = (globalThis.__penTopReadings = []);
const src = fs.readFileSync(APP + '/js/neural-worker.js', 'utf8')
  .replace(/from '\.\/([^']+)'/g, (_, f) => `from '${url('js/' + f)}'`)
  .replace(/'\/vendor\/ort\/ort\.wasm\.min\.mjs'/, `'${url('vendor/ort/ort.wasm.min.mjs')}'`)
  .replace(/'\/vendor\/ort\/'/, `'${url('vendor/ort/')}/'`)
  .replace('return { lpData: lpSlice, T: validT, C };', 'globalThis.__penTopReadings.push({ T: validT, steps: featObj.tensorSteps, lp: lpSlice }); return { lpData: lpSlice, T: validT, C };');
if (!src.includes('__penTopReadings')) throw new Error('js/neural-worker.js changed: update the hook in this script');
const srcWithHook = src + '\nglobalThis.__penTopCombine = (list, o, perOpts = null) => combineReadings(list, languageModel, { ...(meta?.both || {}), ...o }, perOpts);\n';
const om = await import(url('vendor/ort/ort.wasm.min.mjs'));
const wasmDir = APP + '/vendor/ort/';
(om.default || om).env.wasm.wasmBinary = fs.readFileSync(wasmDir + fs.readdirSync(wasmDir).find((f) => f.endsWith('.wasm')));
let toWorker = null, toPage = null;
globalThis.self = { crossOriginIsolated: false, addEventListener: (_, f) => (toWorker = f), postMessage: (d) => toPage({ data: d }) };
const worker = await import('data:text/javascript;base64,' + Buffer.from(srcWithHook).toString('base64'));
globalThis.Worker = class { addEventListener(t, f) { if (t === 'message') toPage = f; } postMessage(d) { toWorker({ data: d }); } terminate() {} };
const { NeuralPassageRecognizer, cam1LineOf } = await import(url('js/neural-recognizer.js'));
const { PassageKinematicsRecorder } = await import(url('js/kinematics.js'));
const { StereoReconstructor } = await import(url('js/stereo-engine.js'));
const net = new NeuralPassageRecognizer(); net.deepRead = DEEP; net.useBothModels = false;

// ── Samples -> the kinematics lines the browser had ──
const norm = (s) => String(s).toLowerCase().replace(/[’`]/g, "'").replace(/[^a-z0-9' ]+/g, ' ').replace(/\s+/g, ' ').trim();
/** Auto-detect flat-desk vs tilted Cam 1 pose from stereoCalib.ey[1] (matches finetune_personal.py:_cam1_pose & letter_test.py). */
const cam1Pose = (d) => {
  let invertY = Boolean(d.invertY);
  let yGain = Number(d.yGain) || 1.41;
  const ey = d.stereoCalib?.ey;
  if (Array.isArray(ey) && ey.length === 3 && Math.abs(ey[1]) > 0.1) {
    if (ey[1] < -0.1) { invertY = true; yGain = 2.37; }
    else { invertY = false; yGain = 1.41; }
  }
  return { invertY, yGain };
};
const recorder = (d, mode, lines) => {
  const k = new PassageKinematicsRecorder();
  const pose = cam1Pose(d);
  k.setConfig({ leverLengthPx: Number(d.leverLengthPx) || 0, mirrorX: d.mirrorX !== false, invertY: pose.invertY, yGain: pose.yGain });
  k.lines = lines.map((samples, i) => ({ number: i + 1, mode, samples, minX: 0, maxX: 0, downCount: samples.length }));
  return k;
};
const gap = (t) => ({ tx: 0, ty: 0, ux: 0, uy: 1, angleValid: false, t, rawPenDown: false, liftPx: 0, gap: true });
/** camera 1 pixels -> the samples ingestTracking() would have stored */
function monoFromStream(rows, w, h) {
  const out = []; let lost = true;
  for (const s of rows) {
    if (!s.v) { if (!lost) out.push(gap(s.t)); lost = true; continue; }
    out.push({ tx: s.x / w, ty: s.y / w, ux: s.ux, uy: s.uy, angleValid: s.av !== 0 && s.av !== false, t: s.t, rawPenDown: true, liftPx: 0, gap: false, aspect: h / w }); lost = false;
  }
  return out;
}
const mono = (d) => {
  if (d.stereoRawLines?.length) {
    const w = d.captureMeta?.cam1?.width || d.stereoCalib?.cam1?.w || 1280;
    const h = d.captureMeta?.cam1?.height || d.stereoCalib?.cam1?.h || 720;
    const dt0 = Number(d.stereoCalib?.dt0Ms || 0);
    const multi = d.stereoRawLines.length > 1;
    return d.stereoRawLines.map((l, i) => {
      let rows = l.cam1 || [];
      if (multi && Array.isArray(d.lines?.[i])) {
        const own = d.lines[i].filter((p) => !p.gap && Number.isFinite(p.t));
        if (own.length >= 2) {
          const tLo = own[0].t - dt0 - 25;
          const tHi = own.at(-1).t - dt0 + 25;
          const clipped = rows.filter((s) => s.t >= tLo && s.t <= tHi);
          if (clipped.length >= 8) rows = clipped;
        }
      }
      return monoFromStream(rows, w, h);
    });
  }
  if (d.lines.some((l) => l.some((p) => Number.isFinite(p.xMm)))) return null;
  const aspect = d.captureMeta?.cam1?.width ? d.captureMeta.cam1.height / d.captureMeta.cam1.width : 0.5625;
  return (d.rawLines || []).map((l) => l.map((s) => (s.gap ? gap(s.t) : { ...s, angleValid: s.av !== 0 && s.av !== false, rawPenDown: true, liftPx: 0, gap: false, aspect })));
};
/** saved camera rows -> the rows the tracker gave */
const back = (a) => a.map((s) => ({ t: s.t, x: s.x, y: s.y, ux: s.ux, uy: s.uy, valid: Boolean(s.v), confidence: s.c, ...(s.av === 0 || s.av === false ? { angleValid: false } : {}) }));
const num = (v) => (Number.isFinite(v) ? v : NaN);
const stereo = (d) => {
  if (!d.lines.some((l) => l.some((p) => Number.isFinite(p.xMm)))) return null;
  if (RESOLVE && d.stereoRawLines?.length && d.stereoCalib) return d.stereoRawLines.map((l, i) => {
    const own = d.stereoRawLines.length > 1 ? (d.lines[i] || []).filter((p) => !p.gap) : []; // raw rows of a line cut out of a take reach 250 ms past it
    return new StereoReconstructor(d.stereoCalib).reconstructSeries(back(l.cam1), back(l.cam2)).filter((q) => q?.valid && (!own.length || (q.t >= own[0].t - 20 && q.t <= own.at(-1).t + 20)))
      .map((q) => ({ xMm: q.xMm, yMm: q.yMm, zMm: q.zMm ?? 0, zValid: Boolean(q.zValid), missMm: q.missMm ?? 0, dxPage: num(q.dPage?.[0]), dyPage: num(q.dPage?.[1]), dzPage: num(q.dPage?.[2]), t: q.t, rawPenDown: Boolean(q.penDown), gap: false }));
  });
  return d.lines.map((l) => l.map((p) => (p.gap ? gap(p.t) : { ...p, dxPage: num(p.dxPage), dyPage: num(p.dyPage), dzPage: num(p.dzPage), missMm: p.missMm ?? 0.5, rawPenDown: Boolean(p.penDown), gap: false })));
};

// ── Errors ──
function align(ref, hyp) { // Levenshtein with a trace: [refChar|null, hypChar|null]
  const n = ref.length, m = hyp.length, D = Array.from({ length: n + 1 }, (_, i) => { const r = new Uint16Array(m + 1); r[0] = i; return r; });
  for (let j = 0; j <= m; j++) D[0][j] = j;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) D[i][j] = Math.min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1));
  const ops = []; let i = n, j = m;
  while (i || j) {
    if (i && j && D[i][j] === D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) ops.push([ref[--i], hyp[--j]]);
    else if (i && D[i][j] === D[i - 1][j] + 1) ops.push([ref[--i], null]);
    else ops.push([null, hyp[--j]]);
  }
  return { d: D[n][m], ops };
}
const err = (ref, hyp) => { const rw = ref ? ref.split(' ') : [], hw = hyp ? hyp.split(' ') : []; return [align(ref, hyp).d, Math.max(1, ref.length), align(rw, hw).d, Math.max(1, rw.length)]; };
/** log P(text | network output), summed over every alignment */
function textLogProb({ lp, T }, text) {
  const V = net.meta.vocab, lab = [0]; for (const ch of text) { const idx = V.indexOf(ch); if (idx > 0) lab.push(idx, 0); }
  const S = lab.length, C = V.length, add = (a, b) => (a > b ? a + Math.log1p(Math.exp(b - a)) : b === -Infinity ? a : b + Math.log1p(Math.exp(a - b)));
  if (T === 0) return -Infinity;
  let a = new Float64Array(S).fill(-Infinity), b = new Float64Array(S).fill(-Infinity); a[0] = lp[0]; if (S > 1) a[1] = lp[lab[1]];
  for (let t = 1; t < T; t++) { for (let s = 0; s < S; s++) { let v = a[s]; if (s > 0) v = add(v, a[s - 1]); if (s > 1 && s % 2 && lab[s] !== lab[s - 2]) v = add(v, a[s - 2]); b[s] = v + lp[t * C + lab[s]]; } [a, b] = [b, a]; }
  return S > 1 ? add(a[S - 1], a[S - 2]) : a[0];
}
let seed = 12345; const rnd = () => ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296);
/**
 * 95% interval via session-grouped cluster bootstrap when >= 3 distinct sessions exist
 * (lines in one session share calibration/lighting/grip, so line-level CIs are 1.5-2x too narrow).
 * Falls back to line-level bootstrap with sqrt(n/(n-1)) widening when < 3 sessions.
 */
function boot(rows, f, clamp0100 = true, B = 4000) {
  const n = rows.length; if (n < 3) return [NaN, NaN];
  const bySess = new Map();
  for (const r of rows) { const k = r.session || 's0'; if (!bySess.has(k)) bySess.set(k, []); bySess.get(k).push(r); }
  const groups = [...bySess.values()];
  const useCluster = groups.length >= 3;
  const c = f(rows), v = [];
  if (useCluster) {
    const G = groups.length;
    for (let b = 0; b < B; b++) {
      const draw = [];
      for (let g = 0; g < G; g++) draw.push(...groups[(rnd() * G) | 0]);
      v.push(c + (f(draw) - c) * Math.sqrt(G / (G - 1)));
    }
  } else {
    for (let b = 0; b < B; b++) v.push(c + (f(Array.from({ length: n }, () => rows[(rnd() * n) | 0])) - c) * Math.sqrt(n / (n - 1)));
  }
  v.sort((a, b) => a - b);
  let lo = v[Math.floor(0.025 * B)], hi = v[Math.floor(0.975 * B)];
  if (clamp0100) { lo = Math.max(0, Math.min(100, lo)); hi = Math.max(0, Math.min(100, hi)); }
  return [lo, hi];
}
const f1 = (x) => (Number.isFinite(x) ? x.toFixed(1) : '-'), pad = (s, n) => String(s).padEnd(n);
const ci = (rows, f, clamp0100 = true) => { const [a, b] = boot(rows, f, clamp0100); return `${f1(f(rows))} [${f1(a)}, ${f1(b)}]`; };

// ── Read (skip letter sheets & slipped offTrack takes; group by calibration session & day) ──
const isLetterSheet = (d) => {
  if (String(d.set || '') === 'letters') return true;
  const w = norm(d.text || '').split(' ').filter(Boolean);
  return w.length >= 5 && w.filter((t) => t.length === 1).length >= 0.8 * w.length;
};
const isSlipped = (d) => (d.captureMeta?.takes || []).some((k) => Boolean(k?.offTrack));
// savedAt is UTC; a day here is this computer's own calendar day (as in ml/finetune_personal.py), so an evening session stays one day
const localDay = (iso) => { const t = new Date(iso || NaN); return Number.isNaN(+t) ? '' : `${t.getFullYear()}-${String(t.getMonth() + 1).padStart(2, '0')}-${String(t.getDate()).padStart(2, '0')}`; };
const dayOf = (d, f) => localDay(d.savedAt) || (f.match(/(\d{4}-\d{2}-\d{2})/)?.[1]) || 'unknown';
const sessionOf = (d, f) => String(d.session || d.sessionId || d.captureMeta?.calibration?.id || dayOf(d, f));

const rawAll = fs.readdirSync(DIR).filter((f) => f.endsWith('.json'))
  .map((f) => {
    try { return { f, d: JSON.parse(fs.readFileSync(path.join(DIR, f))) }; } catch { return null; }
  })
  .filter((x) => x && x.d && Array.isArray(x.d.lines) && typeof x.d.text === 'string');
const skippedLetters = rawAll.filter((s) => isLetterSheet(s.d)).length;
const skippedSlipped = INCLUDE_SLIPPED ? 0 : rawAll.filter((s) => !isLetterSheet(s.d) && isSlipped(s.d)).length;
let S = rawAll
  .filter((s) => !isLetterSheet(s.d) && (INCLUDE_SLIPPED || !isSlipped(s.d)))
  .filter((s) => norm(s.d.text) && norm(s.d.text).includes(norm(only)))
  .filter((s) => (!filterDay || dayOf(s.d, s.f) === filterDay) && (!filterSession || sessionOf(s.d, s.f) === filterSession))
  .sort((a, b) => String(a.d.savedAt).localeCompare(String(b.d.savedAt)) || a.f.localeCompare(b.f));
const seen = new Map(); for (const s of S) seen.set(norm(s.d.text), (seen.get(norm(s.d.text)) || 0) + 1);
const dup = [...seen].filter(([, n]) => n > 1); if (LAST) S = S.filter((s, i) => !S.slice(i + 1).some((q) => norm(q.d.text) === norm(s.d.text)));
if (!S.length) { console.log(`No matching sentence samples in ${DIR} (skipped ${skippedLetters} letter rows, ${skippedSlipped} slipped).`); process.exit(1); }
const rows = S.map((s) => ({ f: s.f, ref: norm(s.d.text), split: s.d.promptSplit || '-', day: dayOf(s.d, s.f), session: sessionOf(s.d, s.f), note: [] }));
// Lines an installed model was tuned on (ml/finetune_personal.py writes them down): fine to look at, not fair to compare on
const tunedOn = (m) => { try { return JSON.parse(fs.readFileSync(`${APP}/models/${m}-meta.json`)).tunedOn || []; } catch { return []; } };
const tunedFiles = { '1cam': new Set(tunedOn('pentop-ctc')), '2cam': new Set(tunedOn('pentop-v4-stereo')) };
tunedFiles.both = new Set([...tunedFiles['1cam'], ...tunedFiles['2cam']]);
const tuned = (r, k) => tunedFiles[k].has(r.f);
const lpDump = [];
for (const [key, build] of [['1cam', mono], ['2cam', stereo]]) {
  for (let i = 0; i < S.length; i++) {
    const d = S[i].d, lines = build(d)?.filter((l) => l.filter((p) => !p.gap).length >= 4); if (!lines?.length) continue;
    readings.length = 0; const k = recorder(d, key === '2cam' ? 'stereo' : 'mono', lines);
    const r = await net.decodeKinematics(k, { zThreshMm: d.stereoCalib?.zThreshMm ?? 1.0, stereoCalib: d.stereoCalib });
    if (!r) { if (net.loadError) throw new Error(net.loadError); continue; }
    const hyp = norm(r.text), raw = norm(r.rawText), ref = rows[i].ref, pts = lines.flat(), ok = pts.filter((p) => !p.gap);
    const sec = lines.reduce((a, l) => { const t = l.filter((p) => !p.gap); return a + Math.max(0, (t.at(-1).t - t[0].t) / 1000); }, 0);
    const fps = sec > 0 ? ok.length / sec : 0;
    rows[i][key] = { hyp, raw, words: err(ref, hyp), greedy: err(ref, raw), ops: align(ref, hyp).ops, conf: r.confidence, score: r.beamScorePerChar, low: r.lowConfidence, steps: Math.max(...readings.map((q) => q.steps)), cap: net.meta.maxSteps, sec, fps };
    if (lines.length === 1 && readings.length) {
      let bestIdx = 0;
      if (r.leverWeights?.length === readings.length) {
        for (let q = 1; q < r.leverWeights.length; q++) if (r.leverWeights[q].weight > r.leverWeights[bestIdx].weight) bestIdx = q;
      }
      rows[i][key].net = readings[bestIdx];
    }
    for (const m of ['words', 'greedy']) { const e = rows[i][key][m]; rows[i][key][m] = [[e[0], e[1]], [e[2], e[3]]]; }
    if (dumpOut) for (const q of readings) lpDump.push({ f: S[i].f, key, ref, T: q.T, lp: Array.from(q.lp, (v) => +v.toFixed(3)) });
    if (lines.length > 1) rows[i].note.push(`${key}: split into ${lines.length} lines`);
    if (rows[i][key].steps >= net.meta.maxSteps) rows[i].note.push(`${key}: at the ${net.meta.maxSteps}-step limit`);
    if (sec > 0 && fps < 20) rows[i].note.push(`${key}: only ${f1(fps)} readings/s`);
    if (key === '2cam') { const one = ok.filter((p) => !p.zValid).length / ok.length; if (one > 0.1) rows[i].note.push(`2cam: ${Math.round(100 * one)}% of frames seen by one camera only`); }
  }
}

// ── Both models together, exactly as the app reads a two-camera line ──
// Single-line samples reuse the cached 2cam + 1cam log-probs directly via __penTopCombine (~2x faster, zero duplicate ONNX runs).
net.useBothModels = true;
for (let i = 0; i < S.length; i++) {
  const d = S[i].d, r = rows[i]; if (!r['1cam'] || !r['2cam'] || !d.stereoRawLines?.length) continue;
  const lines = stereo(d), k = recorder(d, 'stereo', lines); k.lines.forEach((l, q) => (l._stereoSegments = [{ cam1: back(d.stereoRawLines[q]?.cam1 || []), cam2: [] }]));
  k.lines = k.lines.filter((l) => l.samples.filter((p) => !p.gap).length >= 4);
  const cam1Size = d.captureMeta?.cam1?.width ? d.captureMeta.cam1 : undefined;
  if (k.lines.length === 1 && r['1cam'].net && r['2cam'].net && net.activeMode === 'stereo') {
    if (net.meta?.both === false || !cam1LineOf(k.lines[0], cam1Size)) {
      r.note.push('both: camera 1 could not be read beside the two-camera model');
      continue;
    }
    const t0 = performance.now(), C = net.meta.vocab.length;
    const comb = globalThis.__penTopCombine([
      { lpData: r['2cam'].net.lp, T: r['2cam'].net.T, C },
      { lpData: r['1cam'].net.lp, T: r['1cam'].net.T, C },
    ], {});
    const ms = Math.round(performance.now() - t0);
    if (!comb.text) { r.note.push('both: camera 1 could not be read beside the two-camera model'); continue; }
    const hyp = norm(comb.text), e = err(r.ref, hyp);
    const bScore = Number.isFinite(comb.score) ? Number((comb.score / comb.text.length).toFixed(3)) : null;
    const conf = comb.weights[1] > 0.5 ? r['1cam'].conf : r['2cam'].conf;
    const minScore = Number.isFinite(net.meta?.both?.minScorePerChar) ? net.meta.both.minScorePerChar : -0.3;
    const low = !hyp || conf < 55 || (bScore !== null && bScore < minScore);
    r.both = { hyp, words: [[e[0], e[1]], [e[2], e[3]]], score: bScore, low, shares: [{ stereo: Number(comb.weights[0].toFixed(3)), mono: Number(comb.weights[1].toFixed(3)) }], ms };
    continue;
  }
  const b = await net.decodeKinematics(k, { zThreshMm: d.stereoCalib?.zThreshMm ?? 1.0, cam1Size, stereoCalib: d.stereoCalib });
  if (!b?.bothModels) { r.note.push('both: camera 1 could not be read beside the two-camera model'); continue; }
  const hyp = norm(b.text), e = err(r.ref, hyp);
  r.both = { hyp, words: [[e[0], e[1]], [e[2], e[3]]], score: b.beamScorePerChar, low: b.lowConfidence, shares: b.lineResults.map((l) => l.modelShares), ms: b.elapsedMs };
}

// ── All takes of one sentence together: more takes are more evidence, so their total weight grows with their number ──
const together = [];
if (TAKES) for (const [text] of dup) {
  const R = rows.filter((r) => r.ref === text && (r['1cam']?.net || r['2cam']?.net)); if (R.length < 2) continue;
  const list = [], single = [];
  for (const r of R) {
    if (r.both && r['2cam']?.net && r['1cam']?.net) {
      list.push(r['2cam'].net, r['1cam'].net);
      single.push(r.both.words[0]);
    } else if (r['2cam']?.net) {
      list.push(r['2cam'].net);
      single.push(r['2cam'].words[0]);
    } else if (r['1cam']?.net) {
      list.push(r['1cam'].net);
      single.push(r['1cam'].words[0]);
    }
  }
  const inputs = list.map((q) => ({ lpData: q.lp, T: q.T, C: net.meta.vocab.length }));
  const hyp = norm(globalThis.__penTopCombine(inputs, { totalWeight: Number(process.env.PENTOP_TAKES_WEIGHT) || 1 + 0.5 * (R.length - 1) }).text), e = err(text, hyp);
  together.push({ ref: text, n: R.length, session: R[0].session, hyp, words: [[e[0], e[1]], [e[2], e[3]]], single });
}

// ── Report ──
const out = (s = '') => { if (!QUIET) console.log(s); };
const allSessions = [...new Set(rows.map((r) => r.session))];
const allDays = [...new Set(rows.map((r) => r.day))];
out(`${rows.length} sentence samples from ${DIR} (${allSessions.length} session${allSessions.length === 1 ? '' : 's'}, ${allDays.length} day${allDays.length === 1 ? '' : 's'})`
  + (skippedLetters ? ` | skipped ${skippedLetters} letter-sheet rows (use ml/letter_test.py)` : '')
  + (skippedSlipped ? ` | skipped ${skippedSlipped} slipped takes` : '') + '\n');
if (allSessions.length < 3) {
  out(`Note: ${allSessions.length} session(s) — intervals below resample lines; real cross-session range is ~1.5-2x wider. Film on a 2nd day for cross-day CIs.\n`);
}
for (const [i, r] of rows.entries()) {
  out(`${String(i + 1).padStart(2)} ${pad(r.split, 5)} [${r.day}] wrote  ${r.ref}`);
  for (const k of ['1cam', '2cam']) if (r[k]) out(`         ${k}   ${pad(r[k].hyp, 38)} CER ${pad(f1((100 * r[k].words[0][0]) / r[k].words[0][1]), 6)} raw: ${pad(r[k].raw, 38)} conf ${r[k].conf}%  score ${r[k].score?.toFixed(2)}${r[k].low ? '  LOW' : ''}`);
  if (r.both) out(`         both   ${pad(r.both.hyp, 38)} CER ${pad(f1((100 * r.both.words[0][0]) / r.both.words[0][1]), 6)} score ${r.both.score?.toFixed(2)}${r.both.low ? '  LOW' : ''}  share of 1cam ${r.both.shares.map((q) => (q ? q.mono.toFixed(2) : '-')).join(' ')}`);
  if (r.note.length) out('         note   ' + r.note.join('; '));
}
const digits = (r) => /\d/.test(r.ref);
const groups = [['all lines', () => true], ['test lines (sealed)', (r) => r.split === 'eval'], ['train lines', (r) => r.split === 'train'], ['without digits', (r) => !digits(r)], ['with digits', digits]];
if (rows.some((r) => tuned(r, 'both'))) groups.splice(1, 0, ['not tuned on', (r, k) => tunedFiles[k].size && !tuned(r, k)], ['TUNED ON (flatters)', tuned]);
if (allDays.length >= 2) {
  for (const d of allDays) groups.push([`day ${d}`, (r) => r.day === d]);
}
if (allSessions.length >= 2 && allSessions.length <= 8) {
  for (const sid of allSessions) groups.push([`sess ${sid.slice(0, 15)}`, (r) => r.session === sid]);
}
out(`\nPercent wrong [${allSessions.length >= 3 ? '95% session-grouped' : '95% line-level'}]  letters, words    letters, raw      words, words      words, raw`);
for (const k of ['1cam', '2cam']) for (const [g, f] of groups) {
  const R = rows.filter((r) => r[k] && f(r, k)); if (!R.length) continue;
  out(`${k} ${pad(g, 20)} n=${pad(R.length, 3)} ` + [['words', 0], ['greedy', 0], ['words', 1], ['greedy', 1]].map(([m, c]) => pad(ci(R, (Q) => (100 * Q.reduce((a, r) => a + r[k][m][c][0], 0)) / Q.reduce((a, r) => a + r[k][m][c][1], 0)), 18)).join(''));
}
for (const [g, f] of groups) {
  const R = rows.filter((r) => r.both && f(r, 'both')); if (!R.length) continue; const q = (c) => ci(R, (Q) => (100 * Q.reduce((a, r) => a + r.both.words[c][0], 0)) / Q.reduce((a, r) => a + r.both.words[c][1], 0));
  out(`both ${pad(g, 20)} n=${pad(R.length, 3)} ${pad(q(0), 18)}${pad('', 18)}${pad(q(1), 18)}`);
}
const both = rows.filter((r) => r['1cam'] && r['2cam']);
if (both.length > 2) {
  const F = (k, m, c) => (Q) => (100 * Q.reduce((a, r) => a + r[k][m][c][0], 0)) / Q.reduce((a, r) => a + r[k][m][c][1], 0);
  const D = (m, c) => (Q) => F('2cam', m, c)(Q) - F('1cam', m, c)(Q);
  out(`\nTwo cameras minus one, same ${both.length} lines (negative = two cameras better): letters ${ci(both, D('words', 0), false)}, words ${ci(both, D('words', 1), false)}`);
  const B = both.filter((r) => r.both), G = (c, k) => (Q) => (100 * Q.reduce((a, r) => a + r.both.words[c][0] - r[k].words[c][0], 0)) / Q.reduce((a, r) => a + r.both.words[c][1], 0);
  if (B.length > 2) out(`Both models together minus one camera, same ${B.length} lines: letters ${ci(B, G(0, '1cam'), false)}, words ${ci(B, G(1, '1cam'), false)}; minus two cameras: letters ${ci(B, G(0, '2cam'), false)}`);
  const better = both.filter((r) => r['2cam'].words[0][0] < r['1cam'].words[0][0]).length, worse = both.filter((r) => r['2cam'].words[0][0] > r['1cam'].words[0][0]).length;
  out(`  two cameras better on ${better} lines, worse on ${worse}, equal on ${both.length - better - worse}`);
}
for (const k of ['1cam', '2cam']) {
  const R = rows.filter((r) => r[k]); if (!R.length) continue; const C = {}; let ins = 0, tot = 0;
  for (const r of R) for (const [a, b] of r[k].ops) { if (a === null) { ins++; continue; } tot++; const c = (C[a] ||= { n: 0, bad: 0, as: {} }); c.n++; if (a !== b) { c.bad++; const q = b ?? '(missed)'; c.as[q] = (c.as[q] || 0) + 1; } }
  out(`\n${k} letters, worst first (wrong/seen, most often read as; under ~10 seen says little):`);
  const L = Object.entries(C).sort((a, b) => b[1].bad / b[1].n - a[1].bad / a[1].n);
  out('  ' + L.map(([a, c]) => `${a === ' ' ? 'space' : a} ${c.bad}/${c.n}${c.bad ? '>' + Object.entries(c.as).sort((x, y) => y[1] - x[1])[0][0].replace(' ', 'space') : ''}`).join('  ') + `\n  extra letters added: ${ins} (${f1((100 * ins) / tot)} per 100)`);
  const cer = (r) => r[k].words[0][0] / r[k].words[0][1], good = R.filter((r) => cer(r) <= 0.2), bad = R.filter((r) => cer(r) > 0.2), low = (Q) => `${Q.filter((r) => r[k].low).length}/${Q.length}`;
  const auc = (v) => { let s = 0; for (const g of good) for (const b of bad) s += v(g) > v(b) ? 1 : v(g) === v(b) ? 0.5 : 0; return good.length && bad.length ? (s / good.length / bad.length).toFixed(2) : '-'; };
  out(`  low-confidence warning: on ${low(bad)} poor lines (over 20% wrong), on ${low(good)} good ones. Separates good from poor (1 = perfectly): confidence ${auc((r) => r[k].conf)}, score ${auc((r) => r[k].score)}`);
}
// Error rates near 80% say little. This asks something easier: does each recording fit its own sentence better than the other sentences?
for (const k of ['1cam', '2cam']) {
  const R = rows.filter((r) => r[k]?.net), n = R.length; if (n < 5) continue;
  const M = R.map((r) => R.map((q) => textLogProb(r[k].net, q.ref))), rowMean = M.map((m) => m.reduce((a, b) => a + b) / n), colMean = M.map((_, j) => M.reduce((a, m) => a + m[j], 0) / n);
  const Z = M.map((m, i) => m.map((v, j) => v - rowMean[i] - colMean[j])), sum = (p) => p.reduce((a, j, i) => a + Z[i][j], 0), id = R.map((_, i) => i), own = sum(id);
  let ge = 0; const P = 5000; for (let b = 0; b < P; b++) { const p = [...id]; for (let i = n - 1; i > 0; i--) { const j = (rnd() * (i + 1)) | 0; [p[i], p[j]] = [p[j], p[i]]; } if (sum(p) >= own) ge++; }
  const rank = Z.map((m, i) => m.filter((v) => v > m[i]).length), pv = (ge + 1) / (P + 1);
  out(`\n${k} fit test: the right sentence is the best fit among the ${n} recorded ones for ${rank.filter((r) => r === 0).length} lines (guessing: 1), average place ${f1(1 + rank.reduce((a, b) => a + b) / n)} (guessing: ${f1((n + 1) / 2)}), chance of this by luck ${pv < 0.001 ? 'under 0.1%' : (100 * pv).toFixed(1) + '%'}`);
}
if (dup.length) out(`\nSaved more than once: ${dup.map(([t, n]) => `"${t}" x${n}`).join(', ')}${LAST ? ' (last take scored)' : ' (every take scored; --last keeps only the last)'}`);
if (together.length) {
  out('\nTakes read together:');
  for (const g of together) out(`  ${g.n} takes  wrote ${pad(g.ref, 38)} read ${pad(g.hyp, 38)} CER ${pad(f1((100 * g.words[0][0]) / g.words[0][1]), 6)} takes alone ${g.single.map((q) => f1((100 * q[0]) / q[1])).join(' / ')}`);
  const J = (Q) => (100 * Q.reduce((a, g) => a + g.words[0][0], 0)) / Q.reduce((a, g) => a + g.words[0][1], 0);
  const A = (Q) => (100 * Q.reduce((a, g) => a + g.single.reduce((x, q) => x + q[0], 0) / g.n, 0)) / Q.reduce((a, g) => a + g.words[0][1], 0);
  out(`  letters wrong, ${together.length} sentences: together ${ci(together, J)}, one take on average ${ci(together, A)}, difference ${ci(together, (Q) => J(Q) - A(Q), false)}`);
}
// Exact paired comparison against a saved baseline `--json` on the same files (grouped by session when >= 3 sessions!)
if (comparePath) {
  const prevRows = JSON.parse(fs.readFileSync(path.resolve(comparePath), 'utf8'));
  const prevMap = new Map(prevRows.map((p) => [p.f, p]));
  out(`\nPaired comparison vs ${comparePath} (new minus old; negative = better):`);
  for (const k of ['1cam', '2cam', 'both']) {
    const left = rows.filter((r) => tuned(r, k) && r[k] && prevMap.get(r.f)?.[k]).length;
    const pairs = rows.filter((r) => !tuned(r, k) && r[k] && prevMap.get(r.f)?.[k]).map((r) => ({ cur: r[k], prev: prevMap.get(r.f)[k], session: r.session }));
    if (pairs.length < 3) continue;
    const diffFn = (c) => (Q) => {
      const nErr = Q.reduce((a, p) => a + p.cur.words[c][0], 0), oErr = Q.reduce((a, p) => a + p.prev.words[c][0], 0);
      const tot = Q.reduce((a, p) => a + p.cur.words[c][1], 0);
      return (100 * (nErr - oErr)) / Math.max(1, tot);
    };
    const wins = pairs.filter((p) => p.cur.words[0][0] < p.prev.words[0][0]).length;
    const losses = pairs.filter((p) => p.cur.words[0][0] > p.prev.words[0][0]).length;
    out(`  ${pad(k, 5)} n=${pairs.length}  letters ${ci(pairs, diffFn(0), false)}  words ${ci(pairs, diffFn(1), false)}  (better ${wins}, worse ${losses}, tied ${pairs.length - wins - losses})${left ? `  [${left} lines left out: this model was tuned on them]` : ''}`);
  }
}
for (const r of rows) for (const k of ['1cam', '2cam']) if (r[k]) delete r[k].net;
if (jsonOut) fs.writeFileSync(jsonOut, JSON.stringify(rows, null, 1));
if (dumpOut) fs.writeFileSync(dumpOut, JSON.stringify(lpDump));
process.exit(0);
