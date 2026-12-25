/**
 * Pen-pose tracker: aligns a rectified patch of the whole visible barrel (pen top + ~100 px of shaft)
 * instead of a 15x15 spot, and solves position and shaft angle together.
 *
 * Drop-in for DirectHdTipTracker (same lockAt / trackFrame / unlock / setSmoothing and result fields).
 *
 *  - lockAt: the click gives the top. The shaft direction comes from a local Radon search: for each angle the
 *    barrel is averaged along its length, so weak edges (dark pen on dark sleeve) add up over ~90 px.
 *  - trackFrame: coarse NCC search, then Gauss-Newton on (x, y, angle) with robust weights and gain/bias removed.
 *    An adaptive template follows lighting and pen roll; the locked template removes drift while it still matches.
 *  - A frame is only reported as detected when the barrel patch really matches. Bad frames are reported lost.
 */
import { OneEuroFilter } from './vision-engine.js';

const DEG = Math.PI / 180;

export class PenPoseTracker {
  constructor(opts = {}) {
    this.o = { len: 96, over: 6, margin: 5, step: 2, searchR: 44, lostR: 110, minScore: 0.62, anchorMin: 0.8, updateMin: 0.86, alpha: 0.06, ...opts };
    this.filters = [0, 1, 2, 3].map(() => new OneEuroFilter(4.2, 0.12, 1.0));
    this.hdW = 1280;
    this.hdH = 720;
    // Pre-allocated scratch buffers (zero GC per frame!)
    this._bufG = new Float32Array(0);
    this._bufT = new Float32Array(0);
    this._refR = new Float32Array(0);
    this._refJ = new Float32Array(0);
    this._absBuf = [];
    this._patchCoarse = new Float32Array(0);
    this._patchFull = new Float32Array(0);
    this._bestPatch = new Float32Array(0);
    this.unlock();
  }

  setSmoothing(s01) {
    const s = Math.max(0, Math.min(1, s01));
    for (const f of this.filters) {
      f.minCutoff = 6.0 - s * 4.5;
      f.beta = 0.14 - s * 0.08;
    }
  }

  unlock() {
    this.active = false;
    this.lost = false;
    this.lostFrames = 0;
    this.x = this.y = this.th = 0; // th: angle from "straight down", ux = sin(th), uy = cos(th)
    this.vx = this.vy = this.vth = 0;
    this.tpl = this.anchor = null;
    this.anchorStd = 0;
    this.bank = [];
    this.lastScore = 0;
    this.shaftUx = 0;
    this.shaftUy = 1;
    this.lastAngleMethod = 'pose';
    for (const f of this.filters) f.reset();
  }

  /** Reads a gray patch around the pen, blurred by [1 2 1] both ways. Coordinates stay in full-frame pixels. */
  grab(x0, y0, x1, y1, bf, sample) {
    const W = this.hdW, H = this.hdH;
    x0 = Math.max(0, Math.floor(x0)); y0 = Math.max(0, Math.floor(y0));
    x1 = Math.min(W, Math.ceil(x1)); y1 = Math.min(Math.floor(H * bf), Math.ceil(y1));
    if (x1 - x0 < 32 || y1 - y0 < 32) return null;
    const p = sample({ normX: x0 / W, normY: y0 / H, normW: (x1 - x0) / W, normH: (y1 - y0) / H, blindfoldRatio: bf, maxW: 640, maxH: 640 });
    if (!p || !p.imageData) return null;
    if (p.hdW !== W || p.hdH !== H) { // first call: learn the real frame size, then retry
      const kx = p.hdW / W, ky = p.hdH / H;
      this.hdW = p.hdW; this.hdH = p.hdH;
      return this.grab(x0 * kx, y0 * ky, x1 * kx, y1 * ky, bf, sample);
    }
    const { data, width: w, height: h } = p.imageData;
    const len = w * h;
    if (this._bufG.length < len) {
      this._bufG = new Float32Array(len);
      this._bufT = new Float32Array(len);
    }
    const g = this._bufG, t = this._bufT;
    for (let i = 0; i < len; i++) g[i] = (77 * data[i * 4] + 150 * data[i * 4 + 1] + 29 * data[i * 4 + 2]) / 256;
    for (let y = 0; y < h; y++) {
      const r = y * w;
      for (let x = 0; x < w; x++) {
        t[r + x] = (g[r + Math.max(0, x - 1)] + 2 * g[r + x] + g[r + Math.min(w - 1, x + 1)]) * 0.25;
      }
    }
    for (let y = 0; y < h; y++) {
      const a = Math.max(0, y - 1) * w, b = y * w, c = Math.min(h - 1, y + 1) * w;
      for (let x = 0; x < w; x++) g[b + x] = (t[a + x] + 2 * t[b + x] + t[c + x]) * 0.25;
    }
    return { g, w, h, x0: p.srcX, y0: p.srcY, sx: p.srcW / w, sy: p.srcH / h };
  }

  static at(im, X, Y) {
    const x = (X + 0.5 - im.x0) / im.sx - 0.5, y = (Y + 0.5 - im.y0) / im.sy - 0.5;
    if (!(x >= 0 && y >= 0 && x < im.w - 1 && y < im.h - 1)) return NaN;
    const ix = x | 0, iy = y | 0, a = x - ix, b = y - iy, o = iy * im.w + ix, g = im.g;
    return (g[o] * (1 - a) + g[o + 1] * a) * (1 - b) + (g[o + im.w] * (1 - a) + g[o + im.w + 1] * a) * b;
  }

  /** Resolution scale relative to canonical 1280px width (keeps 1080p Continuity Camera identical to 720p). */
  resScale() {
    return Math.max(0.5, Math.min(2.5, (this.hdW || 1280) / 1280));
  }

  /** Local Radon search: angle and barrel width that give two long, straight, opposite edges around the click. */
  findBarrel(im, x, y, thMin = -72 * DEG, thMax = 72 * DEG, dth = 2 * DEG, wantW = 0) {
    const at = PenPoseTracker.at, sRes = this.resScale();
    const V = Math.round(44 * sRes), uMin = Math.round(14 * sRes), uMax = Math.round(100 * sRes), uStep = Math.max(2, Math.round(3 * sRes));
    const wMin = Math.max(5, Math.round(7 * sRes)), wMax = Math.round(56 * sRes);
    const best = { s: -1 };
    for (let th = thMin; th <= thMax + 1e-9; th += dth) {
      const ux = Math.sin(th), uy = Math.cos(th), px = uy, py = -ux; // p: across the barrel
      const d = new Float32Array(2 * V + 1).fill(NaN);
      const sat = (g) => Math.max(-1, Math.min(1, g / 2.5));
      for (let v = -V + 2; v <= V - 2; v++) {
        let sum = 0, n = 0;
        for (let u = uMin; u <= uMax; u += uStep) {
          const X = x + ux * u + px * v, Y = y + uy * u + py * v;
          const g = (at(im, X + 1.5 * px, Y + 1.5 * py) - at(im, X - 1.5 * px, Y - 1.5 * py)) / 3;
          if (g === g) { sum += sat(g); n++; }
        }
        if (n >= 14) d[v + V] = sum / n;
      }
      for (let a = 2; a < d.length - 10; a++) {
        if (!(Math.abs(d[a]) >= Math.abs(d[a - 1] || 0) && Math.abs(d[a]) >= Math.abs(d[a + 1] || 0))) continue;
        for (let w = wMin; w <= wMax && a + w < d.length - 2; w++) {
          const b = a + w, mid = (a + b) / 2 - V;
          if (Math.abs(mid) > 4 * sRes + w * 0.42) continue; // the click must lie on the pen
          if (!(d[a] * d[b] < 0)) continue;
          let s = Math.min(Math.abs(d[a]), Math.abs(d[b])) + 0.25 * Math.max(Math.abs(d[a]), Math.abs(d[b]));
          s *= 1 - (0.012 / sRes) * Math.abs(mid);
          if (wantW) s *= Math.exp(-((w - wantW) ** 2) / (72 * sRes * sRes));
          if (s > best.s) Object.assign(best, { s, th, w, mid });
        }
      }
    }
    return best.s > 0 ? best : null;
  }

  makeGrid(halfW) {
    const sRes = this.resScale();
    const len = Math.round(this.o.len * sRes);
    const over = Math.round(this.o.over * sRes);
    const margin = Math.round(this.o.margin * sRes);
    const step = Math.max(2, Math.round(this.o.step * sRes));
    const U = [], Vv = [], wt = [];
    const vm = Math.ceil(halfW + margin);
    for (let u = -over; u <= len; u += step) for (let v = -vm; v <= vm; v += step) {
      U.push(u); Vv.push(v);
      const inside = Math.abs(v) <= halfW + 1.5 * sRes && u >= -1;
      wt.push((inside ? 1 : 0.35) * (u > len * 0.75 ? 0.6 : 1)); // the hand may cover the lower end
    }
    this.gU = Float32Array.from(U); this.gV = Float32Array.from(Vv); this.gW = Float32Array.from(wt);
    this.coarse = []; // every 3rd point on both axes, for the first search
    const nv = Vv.filter((_, i) => U[i] === -over).length;
    for (let i = 0; i < U.length; i++) if (((i / nv) | 0) % 3 === 0 && (i % nv) % 3 === 0) this.coarse.push(i);
    this._refR = new Float32Array(U.length);
    this._refJ = new Float32Array(U.length * 3);
    this._patchFull = new Float32Array(U.length);
    this._patchCoarse = new Float32Array(this.coarse.length);
    this._bestPatch = new Float32Array(U.length);
  }

  samplePatch(im, x, y, th, idx = null, outBuf = null) {
    const ux = Math.sin(th), uy = Math.cos(th), n = idx ? idx.length : this.gU.length;
    const out = outBuf && outBuf.length === n ? outBuf : new Float32Array(n);
    for (let k = 0; k < n; k++) {
      const i = idx ? idx[k] : k, u = this.gU[i], v = this.gV[i];
      out[k] = PenPoseTracker.at(im, x + ux * u + uy * v, y + uy * u - ux * v);
    }
    return out;
  }

  patchStd(p) {
    let sw = 0, m = 0;
    for (let i = 0; i < p.length; i++) {
      const a = p[i];
      if (a !== a) continue;
      const w = this.gW[i];
      sw += w; m += w * a;
    }
    if (sw < 1) return 0;
    m /= sw;
    let v = 0;
    for (let i = 0; i < p.length; i++) {
      const a = p[i];
      if (a !== a) continue;
      const d = a - m;
      v += this.gW[i] * d * d;
    }
    return Math.sqrt(v / sw);
  }

  /** Weighted zero-mean NCC; points outside the frame are ignored. */
  ncc(p, tpl, idx = null) {
    let sw = 0, mp = 0, mt = 0;
    for (let k = 0; k < p.length; k++) {
      const i = idx ? idx[k] : k, a = p[k], b = tpl[i];
      if (a !== a || b !== b) continue;
      const w = this.gW[i]; sw += w; mp += w * a; mt += w * b;
    }
    if (sw < 0.45 * (idx ? idx.length : p.length) * 0.7) return -1;
    mp /= sw; mt /= sw;
    let c = 0, vp = 0, vt = 0;
    for (let k = 0; k < p.length; k++) {
      const i = idx ? idx[k] : k, a = p[k] - mp, b = tpl[i] - mt;
      if (a !== a || b !== b) continue;
      const w = this.gW[i]; c += w * a * b; vp += w * a * a; vt += w * b * b;
    }
    return vp > 1e-3 && vt > 1e-3 ? c / Math.sqrt(vp * vt) : -1;
  }

  /** Gauss-Newton on (x, y, th) with gain and bias solved in closed form and Tukey-like weights. */
  refine(im, tpl, x, y, th, iters = 12) {
    const n = this.gU.length, at = PenPoseTracker.at, r = this._refR, J = this._refJ, abs = this._absBuf;
    for (let it = 0; it < iters; it++) {
      const ux = Math.sin(th), uy = Math.cos(th);
      let sw = 0, mp = 0, mt = 0;
      const val = r; // reuse
      for (let i = 0; i < n; i++) {
        const u = this.gU[i], v = this.gV[i], X = x + ux * u + uy * v, Y = y + uy * u - ux * v;
        const q = at(im, X, Y), gx = (at(im, X + 1, Y) - at(im, X - 1, Y)) * 0.5, gy = (at(im, X, Y + 1) - at(im, X, Y - 1)) * 0.5;
        val[i] = q;
        J[i * 3] = gx; J[i * 3 + 1] = gy;
        J[i * 3 + 2] = gx * (uy * u - ux * v) + gy * (-ux * u - uy * v);
        if (q === q && gx === gx && gy === gy && tpl[i] === tpl[i]) { const w = this.gW[i]; sw += w; mp += w * q; mt += w * tpl[i]; } else val[i] = NaN;
      }
      if (sw < 1) return null;
      mp /= sw; mt /= sw;
      let c = 0, vt = 0;
      for (let i = 0; i < n; i++) if (val[i] === val[i]) { const w = this.gW[i], b = tpl[i] - mt; c += w * (val[i] - mp) * b; vt += w * b * b; }
      const gain = Math.max(0.4, Math.min(2.5, vt > 1e-3 ? c / vt : 1));
      abs.length = 0;
      for (let i = 0; i < n; i++) if (val[i] === val[i]) { val[i] = val[i] - mp - gain * (tpl[i] - mt); if (i % 3 === 0) abs.push(Math.abs(val[i])); }
      abs.sort((a, b) => a - b);
      const k = Math.max(3, 3.2 * 1.48 * (abs[abs.length >> 1] || 1));
      const A = [0, 0, 0, 0, 0, 0], b = [0, 0, 0];
      let mj0 = 0, mj1 = 0, mj2 = 0;
      for (let i = 0; i < n; i++) if (val[i] === val[i]) { const w = this.gW[i] / sw; mj0 += w * J[i * 3]; mj1 += w * J[i * 3 + 1]; mj2 += w * J[i * 3 + 2]; }
      for (let i = 0; i < n; i++) {
        const e = val[i];
        if (e !== e || Math.abs(e) > k) continue;
        const z = 1 - (e / k) ** 2, w = this.gW[i] * z * z;
        const j0 = J[i * 3] - mj0, j1 = J[i * 3 + 1] - mj1, j2 = J[i * 3 + 2] - mj2;
        A[0] += w * j0 * j0; A[1] += w * j0 * j1; A[2] += w * j0 * j2; A[3] += w * j1 * j1; A[4] += w * j1 * j2; A[5] += w * j2 * j2;
        b[0] -= w * j0 * e; b[1] -= w * j1 * e; b[2] -= w * j2 * e;
      }
      A[0] += 1; A[3] += 1; A[5] += 400;
      const det = A[0] * (A[3] * A[5] - A[4] * A[4]) - A[1] * (A[1] * A[5] - A[4] * A[2]) + A[2] * (A[1] * A[4] - A[3] * A[2]);
      if (!(Math.abs(det) > 1e-6)) return null;
      const d0 = (b[0] * (A[3] * A[5] - A[4] * A[4]) - A[1] * (b[1] * A[5] - A[4] * b[2]) + A[2] * (b[1] * A[4] - A[3] * b[2])) / det;
      const d1 = (A[0] * (b[1] * A[5] - A[4] * b[2]) - b[0] * (A[1] * A[5] - A[4] * A[2]) + A[2] * (A[1] * b[2] - b[1] * A[2])) / det;
      const d2 = (A[0] * (A[3] * b[2] - b[1] * A[4]) - A[1] * (A[1] * b[2] - b[1] * A[2]) + b[0] * (A[1] * A[4] - A[3] * A[2])) / det;
      const lim = (v, m) => Math.max(-m, Math.min(m, v));
      x += lim(d0, 4); y += lim(d1, 4); th += lim(d2, 0.06);
      if (Math.abs(d0) < 0.01 && Math.abs(d1) < 0.01 && Math.abs(d2) < 1e-4) break;
    }
    return { x, y, th };
  }

  lockAt(normX, normY, bf, sample) {
    this.unlock();
    const R0 = Math.round(130 * this.resScale());
    let im = this.grab(normX * this.hdW - R0, normY * this.hdH - Math.round(40 * this.resScale()), normX * this.hdW + R0, normY * this.hdH + R0, bf, sample);
    if (!im) return false;
    const sRes = this.resScale(), R = Math.round(130 * sRes);
    const x = normX * this.hdW, y = normY * this.hdH;
    im = this.grab(x - R, y - Math.round(40 * sRes), x + R, y + R, bf, sample);
    const b = im && this.findBarrel(im, x, y);
    if (!b || b.s < 0.35) return false;
    const f = this.findBarrel(im, x, y, b.th - 2 * DEG, b.th + 2 * DEG, 0.4 * DEG, b.w) || b;
    const cx = x + Math.cos(f.th) * f.mid, cy = y - Math.sin(f.th) * f.mid; // snap click onto barrel centerline
    // Micro-pass centered on the snapped barrel axis to tighten initial angle alignment
    const f2 = this.findBarrel(im, cx, cy, f.th - 1.2 * DEG, f.th + 1.2 * DEG, 0.2 * DEG, f.w) || f;
    this.th = f2.th; this.halfW = f2.w / 2;
    this.x = cx + Math.cos(f2.th) * f2.mid; this.y = cy - Math.sin(f2.th) * f2.mid;
    this.makeGrid(this.halfW);
    this.tpl = this.samplePatch(im, this.x, this.y, this.th);
    this.anchor = this.tpl.slice();
    this.anchorStd = this.patchStd(this.anchor);
    this.bank = [this.anchor];
    this.active = true;
    this.lastScore = 1;
    this.shaftUx = Math.sin(this.th); this.shaftUy = Math.cos(this.th);
    return { normX: this.x / this.hdW, normY: this.y / this.hdH, polarity: 0, contrast: Math.round(f.s * 100), lum: 0, angleDeg: this.th / DEG, widthPx: f.w };
  }

  trackFrame(timestampMs, bf, sample, procW = 384, procH = 216, opts = {}) {
    if (!this.active) return null;
    if (procW && typeof procW === 'object') {
      opts = procW;
      procW = 384;
      procH = 216;
    }
    const t0 = performance.now(), o = this.o, sRes = this.resScale();
    const searchR = o.searchR * sRes, lostR = o.lostR * sRes;
    const R = this.lostFrames > 1 ? Math.min(lostR, searchR + 14 * sRes * this.lostFrames) : searchR;
    const px = this.x + this.vx * 0.8, py = this.y + this.vy * 0.8, pth = this.th + this.vth * 0.5;
    const L = o.len * sRes + 8 * sRes;
    const minStd = Math.max(4.0, this.anchorStd * 0.25);
    const need = this.lostFrames > 1 ? o.minScore + 0.08 : o.minScore;
    const bfYMax = bf * this.hdH;

    // Parse optional epipolar prior from StereoReconstructor.getEpipolarPrior(...)
    const epiPrior = opts?.epipolarPrior || null;
    let epiA = 0, epiB = 0, epiC = 0, hasEpiLine = false;
    if (epiPrior?.line && epiPrior.line.length === 3) {
      const [la, lb, lc] = epiPrior.line;
      const ln = Math.hypot(la, lb);
      if (ln > 1e-9) { epiA = la / ln; epiB = lb / ln; epiC = lc / ln; hasEpiLine = true; }
    }

    let best = null;
    let activeIm = null;

    const tryPoseOn = (img, c, tpl, bias = 0, maxJumpFrom = null, maxJumpR = R + 12) => {
      const p = this.refine(img, tpl, c.x, c.y, c.th);
      if (!p || Math.abs(p.th) > 78 * DEG || p.y >= bfYMax || p.y < 0 || p.x < 0 || p.x >= this.hdW) return;
      const rx = maxJumpFrom ? maxJumpFrom.x : px;
      const ry = maxJumpFrom ? maxJumpFrom.y : py;
      if (Math.hypot(p.x - rx, p.y - ry) > maxJumpR) return;
      const patch = this.samplePatch(img, p.x, p.y, p.th, null, this._patchFull);
      if (this.patchStd(patch) < minStd) return; // reject flat/empty background
      const s = this.ncc(patch, tpl) - bias;
      if (!best || s > best.s + 0.003) {
        this._bestPatch.set(patch);
        best = { x: p.x, y: p.y, th: p.th, s, patch: this._bestPatch, tpl };
        activeIm = img;
      }
    };

    // 0. Fast 1-frame 1D epipolar re-lock (full-frame reach, < 1 ms) when lost and peer camera is valid!
    const epiProbes = this.lostFrames > 0 && epiPrior?.probes?.length ? epiPrior.probes : null;
    if (epiProbes) {
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      const pad = this.halfW + 22 * sRes;
      for (let i = 0; i < epiProbes.length; i++) {
        const pr = epiProbes[i];
        const sx = Math.sin(pr.thetaRad) * L, sy = Math.cos(pr.thetaRad) * L;
        const xLo = Math.min(pr.x, pr.x + sx) - pad;
        const xHi = Math.max(pr.x, pr.x + sx) + pad;
        const yLo = pr.y - pad;
        const yHi = pr.y + sy + pad;
        if (xLo < minX) minX = xLo;
        if (xHi > maxX) maxX = xHi;
        if (yLo < minY) minY = yLo;
        if (yHi > maxY) maxY = yHi;
      }
      const epiIm = this.grab(minX, minY, maxX, maxY, bf, sample);
      if (epiIm) {
        // Transverse unit normal to epipolar line for [-4, 0, +4] px offsets
        let nx = hasEpiLine ? epiA : 0;
        let ny = hasEpiLine ? epiB : 1;
        if (!hasEpiLine && epiProbes.length >= 2) {
          const p0 = epiProbes[0], p1 = epiProbes[epiProbes.length - 1];
          const dm = Math.hypot(p1.x - p0.x, p1.y - p0.y);
          if (dm > 1e-4) { nx = -(p1.y - p0.y) / dm; ny = (p1.x - p0.x) / dm; }
        }
        const transOffs = [-4 * sRes, 0, 4 * sRes];
        const angOffs = [-8 * DEG, 0, 8 * DEG];
        const epiTpls = this.lostFrames > 1 && this.anchor !== this.tpl ? [this.tpl, this.anchor] : [this.tpl];
        const sepPx = 9 * sRes;

        for (const tpl of epiTpls) {
          const cands = [];
          for (let pi = 0; pi < epiProbes.length; pi++) {
            const pr = epiProbes[pi];
            for (let oi = 0; oi < 3; oi++) {
              const X = pr.x + nx * transOffs[oi];
              const Y = pr.y + ny * transOffs[oi];
              if (Y >= bfYMax || Y < 0 || X < 0 || X >= this.hdW) continue;
              for (let ai = 0; ai < 3; ai++) {
                const th = pr.thetaRad + angOffs[ai];
                if (Math.abs(th) > 78 * DEG) continue;
                const s = this.ncc(this.samplePatch(epiIm, X, Y, th, this.coarse, this._patchCoarse), tpl, this.coarse);
                if (cands.length < 4 || s > cands[cands.length - 1].s) {
                  let near = null;
                  for (let ci = 0; ci < cands.length; ci++) {
                    if (Math.hypot(cands[ci].x - X, cands[ci].y - Y) < sepPx) { near = cands[ci]; break; }
                  }
                  if (near) { if (s > near.s) { near.s = s; near.x = X; near.y = Y; near.th = th; } }
                  else cands.push({ s, x: X, y: Y, th });
                  cands.sort((a, b) => b.s - a.s);
                  if (cands.length > 4) cands.pop();
                }
              }
            }
          }
          for (const c of cands) {
            tryPoseOn(epiIm, c, tpl, 0.015, c, 24 * sRes);
          }
          if (best && best.s >= need + 0.08) break;
        }

        // If epipolar crop was downscaled (wide full-frame strip), polish at crisp 1:1 HD resolution
        if (best && best.s >= need && (epiIm.sx > 1.15 || epiIm.sy > 1.15)) {
          const bx = best.x, by = best.y, bth = best.th;
          const bEx = Math.sin(bth) * L, bEy = Math.cos(bth) * L;
          const lm = 36 * sRes + this.halfW;
          const hdIm = this.grab(Math.min(bx, bx + bEx) - lm, by - lm, Math.max(bx, bx + bEx) + lm, by + bEy + lm, bf, sample);
          if (hdIm) {
            const pHd = this.refine(hdIm, best.tpl, bx, by, bth, 10);
            if (pHd && Math.hypot(pHd.x - bx, pHd.y - by) < 16 * sRes && Math.abs(pHd.th) <= 78 * DEG && pHd.y < bfYMax) {
              const patch = this.samplePatch(hdIm, pHd.x, pHd.y, pHd.th, null, this._patchFull);
              if (this.patchStd(patch) >= minStd) {
                const sHd = this.ncc(patch, best.tpl);
                if (sHd >= need) {
                  this._bestPatch.set(patch);
                  best = { x: pHd.x, y: pHd.y, th: pHd.th, s: sHd, patch: this._bestPatch, tpl: best.tpl };
                  activeIm = hdIm;
                }
              }
            }
          }
        }
        // Discard weak epipolar match so normal 2D search gets a clean fallback attempt
        if (best && best.s < need) { best = null; activeIm = null; }
      }
    }

    // Normal tracking & fallback 2D search around predicted pose
    if (!best) {
      const ex = Math.sin(pth) * L, ey = Math.cos(pth) * L, m = R + this.halfW + 14 * sRes;
      const im = this.grab(Math.min(px, px + ex) - m, py - m, Math.max(px, px + ex) + m, py + ey + m, bf, sample);
      if (!im) return this.lostResult(px, py, R, bf, procW, procH, t0);
      activeIm = im;

      // 1. Predicted pose. Normally enough.
      if (this.lostFrames === 0) {
        tryPoseOn(im, { x: px, y: py, th: pth }, this.tpl);
        tryPoseOn(im, { x: this.x, y: this.y, th: this.th }, this.tpl);
      }
      // 2. Coarse search over position and angle when that does not match well
      if (!best || best.s < 0.85) {
        const angs = this.lostFrames > 1 ? [-24, -16, -8, 0, 8, 16, 24] : [-6, 0, 6];
        const tpls = this.lostFrames > 1 ? [this.tpl, ...this.bank.slice(-3)] : [this.tpl], st = this.lostFrames > 1 ? 6 : 5;
        for (const tpl of tpls) {
          const cands = [];
          for (const da of angs) for (let dy = -R; dy <= R; dy += st) for (let dx = -R; dx <= R; dx += st) {
            if (dx * dx + dy * dy > R * R) continue;
            const th = pth + da * DEG, X = px + dx, Y = py + dy;
            const rawNcc = this.ncc(this.samplePatch(im, X, Y, th, this.coarse, this._patchCoarse), tpl, this.coarse);
            let s = rawNcc - 0.0012 * Math.hypot(dx, dy);
            // Soft epipolar penalty ONLY when candidate NCC < 0.85 (never masks a real camera bump!)
            if (hasEpiLine && rawNcc < 0.85) {
              const dEpi = Math.abs(epiA * X + epiB * Y + epiC);
              if (dEpi > 4.0) {
                const exEpi = dEpi - 4.0;
                s -= 0.002 * exEpi * exEpi;
              }
            }
            if (cands.length < 4 || s > cands[cands.length - 1].s) {
              let near = null;
              for (let ci = 0; ci < cands.length; ci++) {
                if (Math.hypot(cands[ci].x - X, cands[ci].y - Y) < 9) { near = cands[ci]; break; }
              }
              if (near) { if (s > near.s) { near.s = s; near.x = X; near.y = Y; near.th = th; } }
              else cands.push({ s, x: X, y: Y, th });
              cands.sort((a, b) => b.s - a.s);
              if (cands.length > 4) cands.pop();
            }
          }
          for (const c of cands) tryPoseOn(im, c, tpl, 0.02);
        }
      }
    }

    if (!best || best.s < need) return this.lostResult(px, py, R, bf, procW, procH, t0);
    // Guard against sticking to background edges after the pen leaves the frame
    const anchorSim = this.ncc(best.patch, this.anchor);
    if (this.lostFrames > 0 && anchorSim < 0.38) {
      let bankBest = anchorSim;
      for (const bt of this.bank) bankBest = Math.max(bankBest, this.ncc(best.patch, bt));
      if (bankBest < 0.50) return this.lostResult(px, py, R, bf, procW, procH, t0);
    }
    if (best.tpl !== this.tpl && this.lostFrames > 1) this.tpl.set(best.tpl);

    // 3. Remove drift against the locked template while the pen still looks the same
    const a = activeIm ? this.refine(activeIm, this.anchor, best.x, best.y, best.th, 8) : null;
    if (a && Math.hypot(a.x - best.x, a.y - best.y) < 6 && Math.abs(a.th - best.th) < 4 * DEG) {
      const patch = this.samplePatch(activeIm, a.x, a.y, a.th, null, this._patchFull), sa = this.ncc(patch, this.anchor);
      if (sa > o.anchorMin) {
        this._bestPatch.set(patch);
        best = { x: a.x, y: a.y, th: a.th, s: Math.max(best.s, sa), patch: this._bestPatch, tpl: best.tpl };
      }
    }
    const jump = Math.hypot(best.x - px, best.y - py);
    // Stereo-gated template adaptation: only adapt while still correlated with original pen anchor
    // AND stereo epipolar miss is small (< 2.5 mm, or single-cam mode where stereoMissMm is null/undefined)
    const stereoOk = opts?.stereoMissMm == null || opts.stereoMissMm < 2.5;
    if (this.lostFrames === 0 && jump < 14 * sRes && anchorSim >= 0.45 && stereoOk) {
      const al = o.alpha + Math.max(0, 0.9 - best.s) * 0.8;
      for (let i = 0; i < this.tpl.length; i++) if (best.patch[i] === best.patch[i]) this.tpl[i] += al * (best.patch[i] - this.tpl[i]);
      const b0 = this.bank[this.bank.length - 1];
      if (best.s > 0.85 && this.ncc(this.tpl, b0) < 0.8) { this.bank.push(this.tpl.slice()); if (this.bank.length > 6) this.bank.splice(1, 1); }
    }

    const fresh = this.lostFrames === 0;
    this.vx = fresh ? best.x - this.x : 0; this.vy = fresh ? best.y - this.y : 0; this.vth = fresh ? best.th - this.th : 0;
    this.x = best.x; this.y = best.y; this.th = best.th;
    this.lost = false; this.lostFrames = 0; this.lastScore = best.s;
    const ux = (this.shaftUx = Math.sin(best.th)), uy = (this.shaftUy = Math.cos(best.th));

    const tSec = timestampMs / 1000, W = this.hdW, H = this.hdH, by = Math.floor(bf * procH);
    const rx = (best.x / W) * procW, ry = (best.y / H) * procH;
    const [sx, sy, su, sv] = [rx, ry, ux, uy].map((v, i) => this.filters[i].filter(v, tSec));
    const um = Math.hypot(su, sv) || 1, conf = Math.round(Math.max(10, Math.min(100, best.s * 100)));
    return {
      detected: true, calibrating: false, bgReady: true, targetLocked: true, directHdLock: true, hdRefined: true,
      ransacInlierPct: conf, angleMethod: 'pose', confidence: conf, computeMs: performance.now() - t0, paperPixelsInspected: 0,
      roi: { x0: 0, y0: 0, x1: procW, y1: by, blindfoldY: by },
      isoRawTip: { x: best.x / W, y: best.y / W }, rawShaftDown: { x: ux, y: uy }, angleValid: true, hdSize: { w: W, h: H },
      rawTip: { x: rx, y: ry }, tip: { x: sx, y: sy }, tipNorm: { x: sx / procW, y: sy / procH },
      shaftDown: { x: su / um, y: sv / um }, basePoint: { x: sx + (su / um) * 42, y: Math.min(by, sy + (sv / um) * 42) },
      angleDeg: best.th / DEG, lockGate: { x: sx, y: sy, radius: (R / W) * procW, lost: false }, mask: null,
    };
  }

  lostResult(px, py, R, bf, procW, procH, t0) {
    this.lostFrames++;
    this.lost = true;
    this.vx *= 0.5; this.vy *= 0.5; this.vth = 0;
    const by = Math.floor(bf * procH);
    return {
      detected: false, calibrating: false, bgReady: true, targetLocked: true, directHdLock: true, confidence: 0,
      computeMs: performance.now() - t0, paperPixelsInspected: 0, roi: { x0: 0, y0: 0, x1: procW, y1: by, blindfoldY: by },
      lockGate: { x: (px / this.hdW) * procW, y: (py / this.hdH) * procH, radius: (R / this.hdW) * procW, lost: true }, mask: null,
    };
  }
}
export { PenPoseTracker as DirectHdTipTracker };
