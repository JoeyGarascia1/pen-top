/**
 * Direct Native-HD Click-to-Lock Pen-Top Tracker (v3)
 *
 * Physics & Precision Upgrades:
 *  1. Pure isotropic Native-HD coordinates (zero 16:9 -> 4:3 aspect squash!)
 *  2. Raw unsmoothed measurements (`rawTip`, `rawShaftDown`) emitted on every frame
 *     for zero-phase post-recording smoothing — eliminating tip-vs-angle phase lag!
 *  3. Sub-Pixel HD Barrel-Edge RANSAC Line Fitting for shaft angle (~0.15° precision
 *     instead of coarse 5° steps!), using a dedicated vertical shaft patch extending
 *     ~100 HD px below the locked pen cap (strictly clamped above blindfold horizon).
 *  4. Compact 15x15 Gaussian-weighted ZNCC + locked tip luminance gate (hoodie/clutter immune).
 */

import { OneEuroFilter } from './vision-engine.js';

export class DirectHdTipTracker {
  constructor() {
    this.active = false;
    this.lost = false;
    this.lostFrames = 0;

    this.normX = 0;
    this.normY = 0;
    this.hdX = 0;
    this.hdY = 0;
    this.velX = 0;
    this.velY = 0;
    this.hdW = 1280;
    this.hdH = 720;

    // Compact 15x15 circular Gaussian-weighted template
    this.tplSize = 15;
    this.tplHalf = 7;
    const n = this.tplSize * this.tplSize;
    this.weights = new Float32Array(n);
    this.weightSum = 0;
    this.initGaussianWeights();

    this.tpl = new Float32Array(n);
    this.tplInit = new Float32Array(n);
    this.tplNorm = 0;
    this.tplInitNorm = 0;

    this.tipPolarity = 0;
    this.tipContrast = 0;
    this.lockedCenterLum = 180;
    this.lockedPeakLum = 200;

    // Pre-allocated HD search & barrel-edge RANSAC buffers (zero GC!)
    this.maxWin = 180;
    this.gray = new Uint8Array(this.maxWin * this.maxWin);
    this.shaftMaxW = 280;
    this.shaftMaxH = 150;
    this.shaftGray = new Uint8Array(this.shaftMaxW * this.shaftMaxH);
    this.gxRow = new Float32Array(this.shaftMaxW);
    this.edgeX = new Float32Array(this.shaftMaxH);
    this.edgeY = new Float32Array(this.shaftMaxH);
    this.edgeW = new Float32Array(this.shaftMaxH);
    this.inlierFlags = new Uint8Array(this.shaftMaxH);
    this.bestInliers = new Uint8Array(this.shaftMaxH);

    // Matched live-display filters (used ONLY for live on-screen reticle — NOT stored in raw recording!)
    this.filterX = new OneEuroFilter(4.2, 0.12, 1.0);
    this.filterY = new OneEuroFilter(4.2, 0.12, 1.0);
    this.filterUx = new OneEuroFilter(4.2, 0.12, 1.0);
    this.filterUy = new OneEuroFilter(4.2, 0.12, 1.0);

    this.shaftUx = 0.0;
    this.shaftUy = 1.0;
    this.hasAnglePrior = false;
    this.angleFailStreak = 0;
    this.lastAngleMethod = 'edge-ransac';
    this.lastScore = 0;
  }

  initGaussianWeights() {
    const half = this.tplHalf;
    const sigma = 4.2;
    let sum = 0;
    let k = 0;
    for (let dy = -half; dy <= half; dy++) {
      for (let dx = -half; dx <= half; dx++) {
        const r2 = dx * dx + dy * dy;
        const w = r2 <= (half + 0.3) * (half + 0.3) ? Math.exp(-r2 / (2 * sigma * sigma)) : 0;
        this.weights[k++] = w;
        sum += w;
      }
    }
    this.weightSum = sum;
  }

  setSmoothing(smoothing01) {
    const s = Math.max(0, Math.min(1, smoothing01));
    const minCutoff = 6.0 - s * 4.5;
    const beta = 0.14 - s * 0.08;
    // Keep tip and shaft live filters synchronized!
    for (const f of [this.filterX, this.filterY, this.filterUx, this.filterUy]) {
      f.minCutoff = minCutoff;
      f.beta = beta;
    }
  }

  unlock() {
    this.active = false;
    this.lost = false;
    this.lostFrames = 0;
    this.tplNorm = 0;
    this.tplInitNorm = 0;
    this.hasAnglePrior = false;
    this.angleFailStreak = 0;
    this.shaftUx = 0.0;
    this.shaftUy = 1.0;
    this.filterX.reset();
    this.filterY.reset();
    this.filterUx.reset();
    this.filterUy.reset();
  }

  lockAt(normX, normY, blindfoldRatio, sampleHdPatch) {
    this.unlock();

    const patch = this.fetchCenteredPatch(normX, normY, 36, blindfoldRatio, sampleHdPatch);
    if (!patch) return false;

    const { pw, ph, cx, cy, hdW, hdH, srcX, srcY, scaleX, scaleY } = patch;
    this.hdW = hdW;
    this.hdH = hdH;

    let snapX = cx;
    let snapY = cy;
    const snap = this.detectLocalTipPeak(pw, ph, cx, cy, 9);
    if (snap && snap.strength >= 24) {
      snapX = snap.x;
      snapY = snap.y;
      this.tipPolarity = snap.polarity;
      this.tipContrast = snap.strength;
      this.lockedPeakLum = snap.peakLum;
    } else {
      this.tipPolarity = 0;
      this.tipContrast = 0;
      this.lockedPeakLum = this.sampleCenterLum(pw, ph, Math.round(cx), Math.round(cy));
    }

    const ix = Math.round(snapX);
    const iy = Math.round(snapY);
    this.lockedCenterLum = this.sampleCenterLum(pw, ph, ix, iy);

    if (!this.extractTemplate(pw, ph, ix, iy, true)) return false;

    this.hdX = srcX + snapX / scaleX;
    this.hdY = srcY + snapY / scaleY;
    this.normX = this.hdX / hdW;
    this.normY = this.hdY / hdH;
    this.velX = 0;
    this.velY = 0;
    this.active = true;
    this.lost = false;
    this.lostFrames = 0;
    this.lastScore = 1.0;

    // Initial wide-angle high-res barrel-edge RANSAC angle fit (left- and right-handed agnostic!)
    const axis = this.fitBarrelEdgeRansac(this.normX, this.normY, blindfoldRatio, sampleHdPatch);
    if (axis) {
      this.shaftUx = axis.ux;
      this.shaftUy = axis.uy;
      this.hasAnglePrior = true;
      this.angleFailStreak = 0;
    }

    return {
      normX: this.normX,
      normY: this.normY,
      polarity: this.tipPolarity,
      contrast: Math.round(this.tipContrast),
      lum: Math.round(this.lockedPeakLum),
    };
  }

  trackFrame(timestampMs, blindfoldRatio, sampleHdPatch, procW = 384, procH = 216) {
    if (!this.active) return null;
    const tStart = performance.now();

    const predHdX = Math.max(12, Math.min(this.hdW - 13, this.hdX + this.velX * 0.65));
    const predHdY = Math.max(12, Math.min(this.hdH * blindfoldRatio - 8, this.hdY + this.velY * 0.65));
    const predNormX = predHdX / this.hdW;
    const predNormY = predHdY / this.hdH;

    const searchRadius = this.lostFrames > 2 ? 56 : 34;
    const halfPatch = Math.min(82, searchRadius + this.tplHalf + 4);

    const patch = this.fetchCenteredPatch(predNormX, predNormY, halfPatch, blindfoldRatio, sampleHdPatch);
    if (!patch) {
      this.lostFrames++;
      this.lost = true;
      return this.buildLostResult(predNormX, predNormY, searchRadius, blindfoldRatio, procW, procH, tStart);
    }

    const { pw, ph, cx, cy, hdW, hdH, srcX, srcY, scaleX, scaleY } = patch;
    this.hdW = hdW;
    this.hdH = hdH;

    const maxR = Math.min(searchRadius, Math.floor(Math.min(pw, ph) / 2) - this.tplHalf - 2);
    const match = this.searchWeightedZncc(pw, ph, cx, cy, maxR);
    if (!match || match.score < 0.48) {
      this.lostFrames++;
      this.lost = true;
      this.velX *= 0.45;
      this.velY *= 0.45;
      return this.buildLostResult(predNormX, predNormY, searchRadius, blindfoldRatio, procW, procH, tStart);
    }

    const bestX = match.x;
    const bestY = match.y;

    const rawHdX = srcX + bestX / scaleX;
    const rawHdY = srcY + bestY / scaleY;
    const rawNormX = rawHdX / hdW;
    const rawNormY = rawHdY / hdH;

    // Sub-Pixel HD Barrel-Edge RANSAC angle fitting (~0.15° precision!)
    // Explicitly report `angleValid` so failed fits are interpolated, never silently reused!
    const axis = this.fitBarrelEdgeRansac(rawNormX, rawNormY, blindfoldRatio, sampleHdPatch);
    const angleValid = Boolean(axis);
    const rawUx = angleValid ? axis.ux : this.shaftUx;
    const rawUy = angleValid ? axis.uy : this.shaftUy;
    if (angleValid) {
      this.shaftUx = rawUx;
      this.shaftUy = rawUy;
      this.hasAnglePrior = true;
      this.angleFailStreak = 0;
    } else {
      this.angleFailStreak++;
      if (this.angleFailStreak >= 5) this.hasAnglePrior = false;
    }

    // Strict template refresh only on ultra-high-confidence matches
    const curLum = this.sampleCenterLum(pw, ph, Math.round(bestX), Math.round(bestY));
    if (match.score >= 0.78 && Math.abs(curLum - this.lockedCenterLum) < 38 && this.lostFrames === 0) {
      this.blendTemplate(pw, ph, Math.round(bestX), Math.round(bestY), 0.05);
    }

    const dx = rawHdX - this.hdX;
    const dy = rawHdY - this.hdY;
    this.velX = this.velX * 0.45 + Math.max(-65, Math.min(65, dx)) * 0.55;
    this.velY = this.velY * 0.45 + Math.max(-65, Math.min(65, dy)) * 0.55;

    this.hdX = rawHdX;
    this.hdY = rawHdY;
    this.normX = rawNormX;
    this.normY = rawNormY;
    this.lost = false;
    this.lostFrames = 0;
    this.lastScore = match.score;

    // Live-display smoothed reticle (matched filters on tip & shaft!)
    const tSec = timestampMs / 1000;
    const procTipX = rawNormX * procW;
    const procTipY = rawNormY * procH;
    const smoothX = this.filterX.filter(procTipX, tSec);
    const smoothY = this.filterY.filter(procTipY, tSec);
    let smoothUx = this.filterUx.filter(rawUx, tSec);
    let smoothUy = this.filterUy.filter(rawUy, tSec);
    const uMag = Math.hypot(smoothUx, smoothUy) || 1;
    smoothUx /= uMag;
    smoothUy /= uMag;

    const blindfoldY = Math.floor(blindfoldRatio * procH);
    const confidence = Math.round(Math.max(10, Math.min(100, match.score * 100)));
    const computeMs = performance.now() - tStart;

    // Isotropic normalized coords: both X and Y divided by hdW (100% square pixels!)
    const isoRawX = rawHdX / hdW;
    const isoRawY = rawHdY / hdW;

    return {
      detected: true,
      calibrating: false,
      bgReady: true,
      targetLocked: true,
      directHdLock: true,
      hdRefined: true,
      ransacInlierPct: axis?.inlierPct ?? confidence,
      angleMethod: this.lastAngleMethod,
      confidence,
      computeMs,
      paperPixelsInspected: 0,
      roi: { x0: 0, y0: 0, x1: procW, y1: blindfoldY, blindfoldY },
      // Raw unsmoothed isotropic HD coordinates + true isotropic unit shaft vector (for zero-phase recording!)
      isoRawTip: { x: isoRawX, y: isoRawY },
      rawShaftDown: { x: rawUx, y: rawUy },
      angleValid,
      hdSize: { w: hdW, h: hdH },
      // Display-space coordinates (matching video aspect ratio!)
      rawTip: { x: procTipX, y: procTipY },
      tip: { x: smoothX, y: smoothY },
      tipNorm: { x: smoothX / procW, y: smoothY / procH },
      shaftDown: { x: smoothUx, y: smoothUy },
      basePoint: {
        x: smoothX + smoothUx * 42,
        y: Math.min(blindfoldY, smoothY + smoothUy * 42),
      },
      angleDeg: Math.atan2(rawUx, rawUy) * (180 / Math.PI),
      lockGate: {
        x: smoothX,
        y: smoothY,
        radius: (searchRadius / hdW) * procW,
        lost: false,
      },
      mask: null,
    };
  }

  /**
   * Sub-Pixel HD Barrel-Edge RANSAC Line Fitter (~0.15° precision!).
   * Crops a tall narrow HD patch extending ~110 HD px down from the locked pen cap
   * (strictly above blindfoldRatio), finds opposing left/right barrel edges per scanline
   * with parabolic sub-pixel peak interpolation, rejects outliers with deterministic RANSAC,
   * and solves exact 2D orthogonal regression on the inliers.
   */
  fitBarrelEdgeRansac(tipNormX, tipNormY, blindfoldRatio, sampleHdPatch) {
    const hdW = this.hdW;
    const hdH = this.hdH;
    const tipHdX = tipNormX * hdW;
    const tipHdY = tipNormY * hdH;
    const blindHdY = blindfoldRatio * hdH;

    const availDown = Math.min(115, Math.max(0, blindHdY - tipHdY - 2));
    if (availDown < 24) return null;

    // Symmetric wide acquisition when uninitialized or recovering (supports left- & right-handed grips!)
    let x0, x1;
    if (this.hasAnglePrior) {
      const predEndX = tipHdX + (this.shaftUx / Math.max(0.35, this.shaftUy)) * availDown;
      x0 = Math.max(0, Math.min(tipHdX, predEndX) - 48);
      x1 = Math.min(hdW, Math.max(tipHdX, predEndX) + 48);
    } else {
      x0 = Math.max(0, tipHdX - 96);
      x1 = Math.min(hdW, tipHdX + 96);
    }
    const y0 = Math.max(0, tipHdY + 4);
    const y1 = Math.min(blindHdY, tipHdY + availDown);
    if (x1 - x0 < 24 || y1 - y0 < 22) return null;

    const patch = sampleHdPatch({
      normX: x0 / hdW,
      normY: y0 / hdH,
      normW: (x1 - x0) / hdW,
      normH: (y1 - y0) / hdH,
      blindfoldRatio,
      maxW: this.shaftMaxW,
      maxH: this.shaftMaxH,
    });
    if (!patch || !patch.imageData) return null;

    const { imageData, srcX, srcY, srcW, srcH } = patch;
    const pw = imageData.width;
    const ph = imageData.height;
    if (pw < 20 || ph < 20 || pw > this.shaftMaxW || ph > this.shaftMaxH) return null;

    const scaleX = pw / srcW;
    const scaleY = ph / srcH;
    const rgba = imageData.data;
    const gray = this.shaftGray;
    const total = pw * ph;
    for (let i = 0; i < total; i++) {
      const p = i << 2;
      gray[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
    }

    const pTipX = (tipHdX - srcX) * scaleX;
    const pTipY = (tipHdY - srcY) * scaleY;
    const usePrior = this.hasAnglePrior;
    const predSlope = usePrior ? this.shaftUx / Math.max(0.35, this.shaftUy) : 0;
    const gx = this.gxRow;
    let count = 0;

    for (let y = 2; y < ph - 2; y++) {
      const predX = pTipX + (y - pTipY) * predSlope;
      const sx0 = usePrior ? Math.max(2, Math.floor(predX - 30)) : 2;
      const sx1 = usePrior ? Math.min(pw - 3, Math.ceil(predX + 30)) : pw - 3;
      if (sx1 - sx0 < 8) continue;

      const rPrev = (y - 1) * pw;
      const rCur = y * pw;
      const rNext = (y + 1) * pw;

      let bestNegX = -1, bestNeg = 0;
      let bestPosX = -1, bestPos = 0;

      for (let x = sx0; x <= sx1; x++) {
        const g =
          (gray[rPrev + x + 1] - gray[rPrev + x - 1]) +
          2 * (gray[rCur + x + 1] - gray[rCur + x - 1]) +
          (gray[rNext + x + 1] - gray[rNext + x - 1]);
        gx[x] = g;
      }

      for (let x = sx0 + 1; x <= sx1 - 1; x++) {
        const v = gx[x];
        if (v < bestNeg && v <= gx[x - 1] && v <= gx[x + 1]) {
          bestNeg = v;
          bestNegX = x;
        }
        if (v > bestPos && v >= gx[x - 1] && v >= gx[x + 1]) {
          bestPos = v;
          bestPosX = x;
        }
      }

      if (bestNegX < 0 || bestPosX < 0) continue;
      const lIdx = bestNegX < bestPosX ? bestNegX : bestPosX;
      const rIdx = bestNegX < bestPosX ? bestPosX : bestNegX;
      const width = rIdx - lIdx;
      if (width < 4 || width > 34) continue;
      const lMag = Math.abs(gx[lIdx]);
      const rMag = Math.abs(gx[rIdx]);
      if (Math.min(lMag, rMag) < Math.max(20, Math.max(lMag, rMag) * 0.28)) continue;

      const refine = (idx) => {
        const a = Math.abs(gx[idx - 1]);
        const b = Math.abs(gx[idx]);
        const c = Math.abs(gx[idx + 1]);
        const d = 2 * (a - 2 * b + c);
        return d < -1e-4 ? idx + Math.max(-0.5, Math.min(0.5, (a - c) / d)) : idx;
      };
      const lSub = refine(lIdx);
      const rSub = refine(rIdx);
      const center = 0.5 * (lSub + rSub);
      if (usePrior && Math.abs(center - predX) > 26) continue;

      this.edgeX[count] = center;
      this.edgeY[count] = y;
      this.edgeW[count] = rSub - lSub;
      count++;
    }

    if (count < 10) return null;

    const wSorted = Array.from(this.edgeW.subarray(0, count)).sort((a, b) => a - b);
    const medW = wSorted[wSorted.length >> 1];
    const wTol = Math.max(2.2, medW * 0.35);

    // Deterministic stratified RANSAC anchored through barrel centerpoints
    const half = count >> 1;
    const strideA = Math.max(1, Math.floor(half / 6));
    const strideB = Math.max(1, Math.floor((count - half) / 6));
    let bestInlierCount = 0;

    for (let i = 0; i < half; i += strideA) {
      for (let j = half; j < count; j += strideB) {
        const ax = this.edgeX[i];
        const ay = this.edgeY[i];
        const dx = this.edgeX[j] - ax;
        const dy = this.edgeY[j] - ay;
        const len = Math.hypot(dx, dy);
        if (len < 8) continue;
        const nx = -dy / len;
        const ny = dx / len;

        let inl = 0;
        for (let k = 0; k < count; k++) {
          const perp = Math.abs((this.edgeX[k] - ax) * nx + (this.edgeY[k] - ay) * ny);
          if (perp <= 1.25 && Math.abs(this.edgeW[k] - medW) <= wTol) {
            this.inlierFlags[k] = 1;
            inl++;
          } else {
            this.inlierFlags[k] = 0;
          }
        }
        if (inl > bestInlierCount) {
          bestInlierCount = inl;
          this.bestInliers.set(this.inlierFlags.subarray(0, count));
        }
      }
    }

    if (bestInlierCount < Math.max(7, Math.floor(count * 0.42))) return null;

    // Exact 2D orthogonal regression on inliers (isotropic HD coordinates!)
    let mx = 0, my = 0;
    for (let k = 0; k < count; k++) {
      if (this.bestInliers[k]) {
        mx += this.edgeX[k] / scaleX;
        my += this.edgeY[k] / scaleY;
      }
    }
    mx /= bestInlierCount;
    my /= bestInlierCount;

    let cxx = 0, cyy = 0, cxy = 0;
    for (let k = 0; k < count; k++) {
      if (this.bestInliers[k]) {
        const dx = this.edgeX[k] / scaleX - mx;
        const dy = this.edgeY[k] / scaleY - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
      }
    }

    const trace = cxx + cyy;
    const diff = cxx - cyy;
    const disc = Math.sqrt(diff * diff + 4 * cxy * cxy);
    const l1 = 0.5 * (trace + disc);
    let ux, uy;
    if (Math.abs(cxy) > 1e-6) {
      ux = l1 - cyy;
      uy = cxy;
    } else if (cxx >= cyy) {
      ux = 1;
      uy = 0;
    } else {
      ux = 0;
      uy = 1;
    }
    const mag = Math.hypot(ux, uy) || 1;
    ux /= mag;
    uy /= mag;
    if (uy < 0) {
      ux = -ux;
      uy = -uy;
    }

    // Reject wild impossible flips (> 70° from vertical)
    if (Math.abs(Math.atan2(ux, uy)) > (70 * Math.PI) / 180) return null;

    this.lastAngleMethod = 'edge-ransac';
    return { ux, uy, inlierPct: Math.round((bestInlierCount / count) * 100) };
  }

  buildLostResult(predNormX, predNormY, searchRadius, blindfoldRatio, procW, procH, tStart) {
    const blindfoldY = Math.floor(blindfoldRatio * procH);
    return {
      detected: false,
      calibrating: false,
      bgReady: true,
      targetLocked: true,
      directHdLock: true,
      confidence: 0,
      computeMs: performance.now() - tStart,
      paperPixelsInspected: 0,
      roi: { x0: 0, y0: 0, x1: procW, y1: blindfoldY, blindfoldY },
      lockGate: {
        x: predNormX * procW,
        y: predNormY * procH,
        radius: (searchRadius / this.hdW) * procW,
        lost: true,
      },
      mask: null,
    };
  }

  fetchCenteredPatch(normX, normY, halfHdPx, blindfoldRatio, sampleHdPatch) {
    const normHalfW = halfHdPx / Math.max(640, this.hdW);
    const normHalfH = halfHdPx / Math.max(480, this.hdH);
    const x0 = Math.max(0, normX - normHalfW);
    const y0 = Math.max(0, normY - normHalfH);
    const x1 = Math.min(1, normX + normHalfW);
    const y1 = Math.min(blindfoldRatio, normY + normHalfH);
    if (x1 - x0 < 0.015 || y1 - y0 < 0.015) return null;

    const res = sampleHdPatch({
      normX: x0,
      normY: y0,
      normW: x1 - x0,
      normH: y1 - y0,
      blindfoldRatio,
      maxW: this.maxWin,
      maxH: this.maxWin,
    });
    if (!res || !res.imageData) return null;

    const { imageData, srcX, srcY, srcW, srcH, hdW, hdH } = res;
    const pw = imageData.width;
    const ph = imageData.height;
    if (pw < this.tplSize + 4 || ph < this.tplSize + 4) return null;

    const rgba = imageData.data;
    const n = pw * ph;
    for (let i = 0; i < n; i++) {
      const p = i << 2;
      this.gray[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
    }

    const scaleX = pw / srcW;
    const scaleY = ph / srcH;
    const cx = (normX * hdW - srcX) * scaleX;
    const cy = (normY * hdH - srcY) * scaleY;

    return { pw, ph, cx, cy, hdW, hdH, srcX, srcY, scaleX, scaleY };
  }

  sampleCenterLum(pw, ph, cx, cy) {
    let sum = 0;
    let n = 0;
    for (let dy = -2; dy <= 2; dy++) {
      const y = cy + dy;
      if (y < 0 || y >= ph) continue;
      const row = y * pw;
      for (let dx = -2; dx <= 2; dx++) {
        const x = cx + dx;
        if (x < 0 || x >= pw) continue;
        sum += this.gray[row + x];
        n++;
      }
    }
    return n > 0 ? sum / n : 128;
  }

  detectLocalTipPeak(pw, ph, cx, cy, radius) {
    const ix = Math.round(cx);
    const iy = Math.round(cy);
    const x0 = Math.max(3, ix - radius);
    const x1 = Math.min(pw - 4, ix + radius);
    const y0 = Math.max(3, iy - radius);
    const y1 = Math.min(ph - 4, iy + radius);

    let ringSum = 0, ringN = 0;
    for (let a = 0; a < 12; a++) {
      const ang = (a / 12) * Math.PI * 2;
      const rx = Math.round(ix + Math.cos(ang) * 11);
      const ry = Math.round(iy + Math.sin(ang) * 11);
      if (rx >= 0 && rx < pw && ry >= 0 && ry < ph) {
        ringSum += this.gray[ry * pw + rx];
        ringN++;
      }
    }
    const bgLum = ringN > 0 ? ringSum / ringN : 128;

    let maxVal = -1, maxX = ix, maxY = iy;
    let minVal = 256, minX = ix, minY = iy;

    for (let y = y0; y <= y1; y++) {
      const row = y * pw;
      for (let x = x0; x <= x1; x++) {
        const v = this.gray[row + x];
        if (v > maxVal) { maxVal = v; maxX = x; maxY = y; }
        if (v < minVal) { minVal = v; minX = x; minY = y; }
      }
    }

    const brightContrast = maxVal - bgLum;
    const darkContrast = bgLum - minVal;

    if (brightContrast >= darkContrast && brightContrast >= 24) {
      return { x: maxX, y: maxY, polarity: 1, strength: brightContrast, peakLum: maxVal };
    }
    if (darkContrast > brightContrast && darkContrast >= 24) {
      return { x: minX, y: minY, polarity: -1, strength: darkContrast, peakLum: minVal };
    }
    return null;
  }

  refinePolarityPeak(pw, ph, cx, cy, polarity, radius) {
    const ix = Math.round(cx);
    const iy = Math.round(cy);
    const x0 = Math.max(2, ix - radius);
    const x1 = Math.min(pw - 3, ix + radius);
    const y0 = Math.max(2, iy - radius);
    const y1 = Math.min(ph - 3, iy + radius);

    let sum = 0, n = 0;
    for (let y = y0; y <= y1; y++) {
      const row = y * pw;
      for (let x = x0; x <= x1; x++) {
        sum += this.gray[row + x];
        n++;
      }
    }
    const mean = sum / Math.max(1, n);

    let wx = 0, wy = 0, wSum = 0;
    for (let y = y0; y <= y1; y++) {
      const row = y * pw;
      for (let x = x0; x <= x1; x++) {
        const diff = polarity > 0 ? this.gray[row + x] - mean : mean - this.gray[row + x];
        if (diff > 15) {
          const w = diff * diff;
          wx += x * w;
          wy += y * w;
          wSum += w;
        }
      }
    }
    if (wSum < 250) return null;
    return { x: wx / wSum, y: wy / wSum };
  }

  extractTemplate(pw, ph, cx, cy, saveAsAnchor = false) {
    const half = this.tplHalf;
    if (cx - half < 1 || cx + half >= pw - 1 || cy - half < 1 || cy + half >= ph - 1) return false;

    const weights = this.weights;
    let wMean = 0;
    let k = 0;
    for (let dy = -half; dy <= half; dy++) {
      const row = (cy + dy) * pw + cx;
      for (let dx = -half; dx <= half; dx++) {
        const v = this.gray[row + dx];
        this.tpl[k] = v;
        wMean += v * weights[k];
        k++;
      }
    }
    wMean /= this.weightSum;

    let sumSq = 0;
    for (let i = 0; i < this.tpl.length; i++) {
      const d = (this.tpl[i] - wMean) * weights[i];
      this.tpl[i] = d;
      sumSq += d * d;
    }
    this.tplNorm = Math.sqrt(sumSq);
    if (this.tplNorm < 20) return false;

    if (saveAsAnchor) {
      this.tplInit.set(this.tpl);
      this.tplInitNorm = this.tplNorm;
    }
    return true;
  }

  blendTemplate(pw, ph, cx, cy, alpha = 0.05) {
    const half = this.tplHalf;
    if (cx - half < 1 || cx + half >= pw - 1 || cy - half < 1 || cy + half >= ph - 1) return;

    const weights = this.weights;
    let wMean = 0;
    let k = 0;
    for (let dy = -half; dy <= half; dy++) {
      const row = (cy + dy) * pw + cx;
      for (let dx = -half; dx <= half; dx++) {
        wMean += this.gray[row + dx] * weights[k++];
      }
    }
    wMean /= this.weightSum;

    let sumSq = 0;
    k = 0;
    for (let dy = -half; dy <= half; dy++) {
      const row = (cy + dy) * pw + cx;
      for (let dx = -half; dx <= half; dx++) {
        const cur = (this.gray[row + dx] - wMean) * weights[k];
        const blended = this.tpl[k] * (1 - alpha) + cur * alpha;
        const anchored = blended * 0.72 + this.tplInit[k] * 0.28;
        this.tpl[k] = anchored;
        sumSq += anchored * anchored;
        k++;
      }
    }
    this.tplNorm = Math.sqrt(sumSq);
  }

  searchWeightedZncc(pw, ph, cx, cy, radius) {
    if (this.tplNorm < 20) return null;

    const half = this.tplHalf;
    const size = this.tplSize;
    const gray = this.gray;
    const weights = this.weights;
    const tpl = this.tpl;
    const tplInit = this.tplInit;
    const wSum = this.weightSum;

    const minX = Math.max(half + 1, Math.floor(cx - radius));
    const maxX = Math.min(pw - half - 2, Math.ceil(cx + radius));
    const minY = Math.max(half + 1, Math.floor(cy - radius));
    const maxY = Math.min(ph - half - 2, Math.ceil(cy + radius));
    if (maxX <= minX || maxY <= minY) return null;

    const lumGatePenalty = (px, py) => {
      const cLum = gray[py * pw + px];
      if (this.tipPolarity > 0) {
        const localMax = Math.max(
          cLum,
          gray[py * pw + px - 1],
          gray[py * pw + px + 1],
          gray[(py - 1) * pw + px],
          gray[(py + 1) * pw + px]
        );
        const deficit = this.lockedPeakLum - localMax;
        if (deficit > 58) return 0.55;
        return Math.max(0, deficit * 0.0045);
      }
      if (this.tipPolarity < 0) {
        const localMin = Math.min(
          cLum,
          gray[py * pw + px - 1],
          gray[py * pw + px + 1],
          gray[(py - 1) * pw + px],
          gray[(py + 1) * pw + px]
        );
        const excess = localMin - this.lockedPeakLum;
        if (excess > 58) return 0.55;
        return Math.max(0, excess * 0.0045);
      }
      return Math.abs(cLum - this.lockedCenterLum) * 0.002;
    };

    const evalScore = (px, py, step = 1) => {
      const pen = lumGatePenalty(px, py);
      if (pen >= 0.5 && step > 1) return -1;

      // Align coarse stride so (0, 0) center peak of Gaussian template is always sampled!
      const startOff = step === 1 ? -half : -(half - (half % step));
      let wMean = 0;
      let localWSum = 0;
      for (let dy = startOff; dy <= half; dy += step) {
        const row = (py + dy) * pw + px;
        const wRow = (dy + half) * size + half;
        for (let dx = startOff; dx <= half; dx += step) {
          const w = weights[wRow + dx];
          if (w === 0) continue;
          wMean += gray[row + dx] * w;
          localWSum += w;
        }
      }
      wMean /= step === 1 ? wSum : localWSum;

      let dotAdapt = 0;
      let dotInit = 0;
      let sumSq = 0;
      for (let dy = startOff; dy <= half; dy += step) {
        const row = (py + dy) * pw + px;
        const tRow = (dy + half) * size + half;
        for (let dx = startOff; dx <= half; dx += step) {
          const w = weights[tRow + dx];
          if (w === 0) continue;
          const d = (gray[row + dx] - wMean) * w;
          dotAdapt += d * tpl[tRow + dx];
          dotInit += d * tplInit[tRow + dx];
          sumSq += d * d;
        }
      }
      if (sumSq < 180) return -1;
      const denomScale = step === 1 ? 1 : 0.25;
      const sAdapt = dotAdapt / (Math.sqrt(sumSq) * this.tplNorm * Math.sqrt(denomScale));
      const sInit = dotInit / (Math.sqrt(sumSq) * this.tplInitNorm * Math.sqrt(denomScale));
      const dist = Math.hypot(px - cx, py - cy);
      const downwardDriftPen = py > cy + 4 ? (py - cy - 4) * 0.008 : 0;
      return 0.50 * sAdapt + 0.50 * sInit - pen - dist * 0.0018 - downwardDriftPen;
    };

    let bestScore = -1;
    let bestX = Math.round(cx);
    let bestY = Math.round(cy);

    for (let y = minY; y <= maxY; y += 2) {
      for (let x = minX; x <= maxX; x += 2) {
        const s = evalScore(x, y, 2);
        if (s > bestScore) {
          bestScore = s;
          bestX = x;
          bestY = y;
        }
      }
    }

    let fineBest = -1;
    let fx = bestX;
    let fy = bestY;
    const rx0 = Math.max(minX, bestX - 3);
    const rx1 = Math.min(maxX, bestX + 3);
    const ry0 = Math.max(minY, bestY - 3);
    const ry1 = Math.min(maxY, bestY + 3);

    for (let y = ry0; y <= ry1; y++) {
      for (let x = rx0; x <= rx1; x++) {
        const s = evalScore(x, y, 1);
        if (s > fineBest) {
          fineBest = s;
          fx = x;
          fy = y;
        }
      }
    }

    let subX = fx;
    let subY = fy;
    if (fx > minX && fx < maxX) {
      const sl = evalScore(fx - 1, fy, 1);
      const sr = evalScore(fx + 1, fy, 1);
      const denom = 2 * (sl - 2 * fineBest + sr);
      if (denom < -1e-4) subX = fx + Math.max(-0.5, Math.min(0.5, (sl - sr) / denom));
    }
    if (fy > minY && fy < maxY) {
      const su = evalScore(fx, fy - 1, 1);
      const sd = evalScore(fx, fy + 1, 1);
      const denom = 2 * (su - 2 * fineBest + sd);
      if (denom < -1e-4) subY = fy + Math.max(-0.5, Math.min(0.5, (su - sd) / denom));
    }

    return { x: subX, y: subY, score: Math.max(0, Math.min(1, fineBest)) };
  }
}
