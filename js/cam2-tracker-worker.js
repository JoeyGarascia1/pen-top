/**
 * Dedicated Cam 2 Tracking Worker (A6 — Apple M1 Main-Thread Offload)
 *
 * Receives live VideoFrames from MediaStreamTrackProcessor({ track, maxBufferSize: 1 })
 * on Cam 2 (60 fps iPhone Continuity Camera), runs PenPoseTracker off the main thread on
 * a dedicated CPU core using an OffscreenCanvas tight-crop ROI, and posts lightweight
 * tracking results back to app.js on the exact main-thread performance.now() epoch.
 */
import { PenPoseTracker } from './pen-pose-tracker.js';

const tracker = new PenPoseTracker();
let canvas = null;
let ctx = null;

let blindfoldRatio = 0.62;
let mainTimeOrigin = self.performance.timeOrigin;
let latestPrior = null;
let latestMissMm = null;
let latestPriorMs = 0;
let activeReader = null;
let loopToken = 0;
let isRecording = false;
let epochOffset = null;
let epochSamples = 0;
let stepDriftStreak = 0;

function ensureCanvas(w, h) {
  if (!canvas) {
    canvas = new OffscreenCanvas(Math.max(64, w), Math.max(64, h));
    ctx = canvas.getContext('2d', { willReadFrequently: true });
  }
  if (w > canvas.width) canvas.width = w;
  if (h > canvas.height) canvas.height = h;
}

function sampleVideoFrame(frame, { normX, normY, normW, normH, blindfoldRatio: bf, maxW, maxH }) {
  const hdW = frame.displayWidth || frame.codedWidth || 0;
  const hdH = frame.displayHeight || frame.codedHeight || 0;
  if (!hdW || !hdH) return null;
  const blindfoldHdY = Math.floor(bf * hdH);
  const srcX = Math.max(0, Math.floor(normX * hdW));
  const srcY = Math.max(0, Math.floor(normY * hdH));
  const srcX1 = Math.min(hdW, Math.ceil((normX + normW) * hdW));
  const srcY1 = Math.min(blindfoldHdY, Math.ceil((normY + normH) * hdH));
  const srcW = srcX1 - srcX;
  const srcH = srcY1 - srcY;
  if (srcW < 16 || srcH < 20) return null;
  const scale = Math.min(1, maxW / srcW, maxH / srcH);
  const pw = Math.max(16, Math.round(srcW * scale));
  const ph = Math.max(20, Math.round(srcH * scale));
  ensureCanvas(pw, ph);
  ctx.drawImage(frame, srcX, srcY, srcW, srcH, 0, 0, pw, ph);
  return {
    imageData: ctx.getImageData(0, 0, pw, ph),
    srcX,
    srcY,
    srcW,
    srcH,
    hdW,
    hdH,
  };
}

function applyTrackerState(s) {
  tracker.unlock();
  if (!s || !s.active) return;
  tracker.hdW = s.hdW || 1280;
  tracker.hdH = s.hdH || 720;
  tracker.x = s.x;
  tracker.y = s.y;
  tracker.th = s.th;
  tracker.vx = s.vx || 0;
  tracker.vy = s.vy || 0;
  tracker.vth = s.vth || 0;
  tracker.sv = s.sv || 1;
  tracker.halfW = s.halfW;
  tracker.makeGrid(tracker.halfW);
  tracker.marks = s.marks || 0;
  tracker.useEnd = Boolean(s.useEnd);
  tracker.endOk = Boolean(s.endOk);
  tracker.trusted = Boolean(s.trusted);
  tracker.blind = s.blind || 0;
  tracker.okRun = s.okRun || 0;
  tracker.farHit = s.farHit || 0;
  tracker.endMed = s.endMed ?? null;
  tracker.lastEnd = s.lastEnd ?? null;
  tracker.endCosts = Array.isArray(s.endCosts) ? s.endCosts.slice() : [];
  tracker.end = s.end
    ? { ...s.end, T: s.end.T ? Float32Array.from(s.end.T) : null }
    : null;
  tracker.tpl = s.tpl ? Float32Array.from(s.tpl) : null;
  tracker.anchor = s.anchor ? Float32Array.from(s.anchor) : null;
  tracker.anchorStd = s.anchorStd || 0;
  tracker.bank = Array.isArray(s.bank) ? s.bank.map((b) => Float32Array.from(b)) : (tracker.anchor ? [tracker.anchor] : []);
  tracker.active = Boolean(tracker.tpl && tracker.anchor);
  tracker.lost = Boolean(s.lost);
  tracker.lostFrames = s.lostFrames || 0;
  tracker.lastScore = s.lastScore || 1;
  tracker.shaftUx = Math.sin(tracker.th);
  tracker.shaftUy = Math.cos(tracker.th);
  tracker.otherSpot = Boolean(s.otherSpot);
  for (const f of tracker.filters) f.reset();
}

async function stopLoop() {
  loopToken++;
  const r = activeReader;
  activeReader = null;
  if (r) {
    try { await r.cancel(); } catch { /* ignore */ }
  }
}

async function runReadLoop(readable, token) {
  let reader = null;
  let presented = 0;
  let prevTsMs = null;
  let baseDtMs = null;
  const dtRing = new Float64Array(32);
  const dtSort = new Float64Array(32);
  let dtCount = 0;
  let dtIdx = 0;
  epochOffset = null;
  epochSamples = 0;
  stepDriftStreak = 0;
  const originDeltaMs = self.performance.timeOrigin - mainTimeOrigin;

  try {
    reader = readable.getReader();
    activeReader = reader;
    while (token === loopToken) {
      const { value: frame, done } = await reader.read();
      if (done || !frame) break;
      try {
        if (token !== loopToken) break;
        const mainNow = performance.now() + originDeltaMs;
        const tsMs = typeof frame.timestamp === 'number' && Number.isFinite(frame.timestamp)
          ? frame.timestamp / 1000
          : mainNow;
        if (prevTsMs !== null) {
          const dt = tsMs - prevTsMs;
          if (dt > 4 && dt < 90) {
            dtRing[dtIdx] = dt;
            dtIdx = (dtIdx + 1) & 31;
            if (dtCount < 32) dtCount++;
            if (dtCount >= 6) {
              for (let k = 0; k < dtCount; k++) dtSort[k] = dtRing[k];
              dtSort.subarray(0, dtCount).sort();
              baseDtMs = dtSort[Math.floor(dtCount * 0.25)];
            }
          }
          if (baseDtMs && dt > baseDtMs * 1.6 && dt < 2000) {
            presented += Math.max(1, Math.round(dt / baseDtMs));
          } else {
            presented++;
          }
        } else {
          presented++;
        }
        prevTsMs = tsMs;
        // Anchor Chromium's VideoFrame capture clock onto main-thread performance.now() epoch
        // using a running minimum latency offset (stable deltas, sub-ms alignment with Cam 1 rVFC).
        // Also re-anchor on sustained > 250 ms idle USB/Continuity Camera PTS steps (not mid-recording).
        const curDiff = epochOffset === null ? Infinity : Math.abs((tsMs + epochOffset) - mainNow);
        if (epochOffset === null || curDiff > 4000) {
          epochOffset = mainNow - tsMs;
          epochSamples = 1;
          stepDriftStreak = 0;
        } else if (epochSamples < 40) {
          epochOffset = Math.min(epochOffset, mainNow - tsMs);
          epochSamples++;
          stepDriftStreak = 0;
        } else if (!isRecording && curDiff > 250) {
          stepDriftStreak++;
          if (stepDriftStreak >= 30) {
            epochOffset = mainNow - tsMs;
            epochSamples = 1;
            stepDriftStreak = 0;
          }
        } else {
          stepDriftStreak = 0;
        }
        const sharedMs = tsMs + epochOffset;

        const hdW = frame.displayWidth || frame.codedWidth || 1280;
        const hdH = frame.displayHeight || frame.codedHeight || 720;
        const procW = 384;
        const procH = Math.max(120, Math.round((384 / (hdW / hdH)) / 2) * 2);

        let track2;
        if (tracker.active) {
          const priorFresh = latestPriorMs > 0 && Math.abs(sharedMs - latestPriorMs) < 150;
          const opts = {
            epipolarPrior: priorFresh ? latestPrior : null,
            stereoMissMm: priorFresh ? latestMissMm : null,
          };
          track2 = tracker.trackFrame(
            sharedMs,
            blindfoldRatio,
            (req) => sampleVideoFrame(frame, req),
            procW,
            procH,
            opts
          );
        } else {
          track2 = { detected: false, targetLocked: false, confidence: 0, paperPixelsInspected: 0 };
        }

        self.postMessage({
          type: 'frame',
          sharedMs,
          presented,
          procW,
          procH,
          hdW,
          hdH,
          track2,
          snap: {
            active: tracker.active,
            x: tracker.x,
            y: tracker.y,
            th: tracker.th,
            sv: tracker.sv,
            halfW: tracker.halfW,
            endOk: tracker.endOk,
            shaftUx: tracker.shaftUx,
            shaftUy: tracker.shaftUy,
            lost: tracker.lost,
            lostFrames: tracker.lostFrames,
            lastScore: tracker.lastScore,
            hdW: tracker.hdW,
            hdH: tracker.hdH,
          },
        });
      } finally {
        // CRITICAL: always close every VideoFrame to avoid GPU IOSurface exhaustion on 8 GB M1!
        frame.close();
      }
    }
  } catch (err) {
    if (token === loopToken) {
      self.postMessage({ type: 'error', error: err?.message || String(err) });
    }
  } finally {
    if (activeReader === reader) activeReader = null;
    if (reader) {
      try { await reader.cancel(); } catch { /* ignore */ }
    }
  }
}

self.addEventListener('message', (e) => {
  const msg = e.data;
  if (!msg || typeof msg !== 'object') return;
  if (msg.type === 'init') {
    stopLoop().then(() => {
      if (typeof msg.mainTimeOrigin === 'number') mainTimeOrigin = msg.mainTimeOrigin;
      if (typeof msg.blindfoldRatio === 'number') blindfoldRatio = msg.blindfoldRatio;
      if (typeof msg.smoothing === 'number') tracker.setSmoothing(msg.smoothing);
      latestPrior = null;
      latestMissMm = null;
      latestPriorMs = 0;
      if (msg.readable) {
        const token = ++loopToken;
        runReadLoop(msg.readable, token);
      }
    });
  } else if (msg.type === 'syncState') {
    applyTrackerState(msg.state);
  } else if (msg.type === 'unlock') {
    tracker.unlock();
    latestPrior = null;
    latestMissMm = null;
    latestPriorMs = 0;
  } else if (msg.type === 'config') {
    if (typeof msg.blindfoldRatio === 'number') blindfoldRatio = msg.blindfoldRatio;
    if (typeof msg.smoothing === 'number') tracker.setSmoothing(msg.smoothing);
    if (typeof msg.recording === 'boolean') isRecording = msg.recording;
  } else if (msg.type === 'reanchorClock') {
    epochOffset = null;
    epochSamples = 0;
    stepDriftStreak = 0;
  } else if (msg.type === 'prior') {
    latestPrior = msg.epipolarPrior || null;
    latestMissMm = Number.isFinite(msg.stereoMissMm) ? msg.stereoMissMm : null;
    latestPriorMs = Number.isFinite(msg.priorMs) ? msg.priorMs : 0;
  } else if (msg.type === 'stop') {
    stopLoop();
    tracker.unlock();
    latestPrior = null;
    latestMissMm = null;
    latestPriorMs = 0;
    if (canvas) {
      canvas.width = 0;
      canvas.height = 0;
      canvas = null;
      ctx = null;
    }
  }
});
