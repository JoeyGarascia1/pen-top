/**
 * Plain-Pen Top-Tip Computer Vision & 2D PCA Shaft Tracker
 *
 * Strictly enforces the "zero paper in sight" rule:
 * Only pixels strictly ABOVE `blindfoldY` (and within the horizontal ROI)
 * are ever inspected. Everything below the blindfold horizon is completely
 * ignored by the pixel pipeline.
 */

export class OneEuroFilter {
  constructor(minCutoff = 1.4, beta = 0.04, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  reset() {
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  alpha(cutoff, dt) {
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / dt);
  }

  filter(x, tSec) {
    if (!Number.isFinite(x)) {
      return this.xPrev !== null ? this.xPrev : 0;
    }
    if (!Number.isFinite(tSec)) {
      if (this.xPrev === null) {
        this.xPrev = x;
        this.dxPrev = 0;
        return x;
      }
      return this.xPrev;
    }
    if (this.xPrev === null || this.tPrev === null) {
      this.xPrev = x;
      this.dxPrev = 0;
      this.tPrev = tSec;
      return x;
    }
    const rawDt = tSec - this.tPrev;
    const dt = Math.max(1e-4, Math.min(0.25, Number.isFinite(rawDt) ? rawDt : 1 / 60));
    const dx = (x - this.xPrev) / dt;
    const aD = this.alpha(this.dCutoff, dt);
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;

    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const a = this.alpha(cutoff, dt);
    const xHat = a * x + (1 - a) * this.xPrev;

    this.xPrev = xHat;
    this.dxPrev = dxHat;
    this.tPrev = tSec;
    return xHat;
  }
}

export class PlainPenVisionEngine {
  constructor(width = 320, height = 240) {
    this.width = width;
    this.height = height;
    const size = width * height;

    // Background model (running mean + noise floor per pixel)
    this.bgR = new Float32Array(size);
    this.bgG = new Float32Array(size);
    this.bgB = new Float32Array(size);
    this.bgVar = new Float32Array(size);
    this.bgReady = false;
    this.calibrating = false;
    this.calibFrames = 0;
    this.calibTargetFrames = 28;
    this.calibSumR = new Float32Array(size);
    this.calibSumG = new Float32Array(size);
    this.calibSumB = new Float32Array(size);
    this.calibSumSq = new Float32Array(size);

    // Previous frame for motion mode
    this.prevGray = new Uint8Array(size);
    this.hasPrev = false;
    this.motionPersist = new Float32Array(size);

    // Reusable binary masks & labels
    this.rawMask = new Uint8Array(size);
    this.cleanMask = new Uint8Array(size);
    this.labels = new Int32Array(size);
    this.queue = new Int32Array(size);

    // Pre-allocated zero-GC buffers for Stage-2 Native-HD Sub-Pixel Edge RANSAC refinement
    this.maxPatchW = 220;
    this.maxPatchH = 260;
    this.hdGray = new Uint8Array(this.maxPatchW * this.maxPatchH);
    this.hdGx = new Float32Array(this.maxPatchW);
    this.sampleX = new Float32Array(this.maxPatchH);
    this.sampleY = new Float32Array(this.maxPatchH);
    this.sampleW = new Float32Array(this.maxPatchH);
    this.inlierFlags = new Uint8Array(this.maxPatchH);
    this.bestInliers = new Uint8Array(this.maxPatchH);

    // Filters for smooth sub-pixel tracking
    this.filterX = new OneEuroFilter(1.6, 0.045, 1.0);
    this.filterY = new OneEuroFilter(1.6, 0.045, 1.0);
    this.filterUx = new OneEuroFilter(1.5, 0.03, 1.0);
    this.filterUy = new OneEuroFilter(1.5, 0.03, 1.0);

    // Tracking state
    this.lastTip = null;
    this.prevTip = null;
    this.velX = 0;
    this.velY = 0;
    this.missedFrames = 0;

    // Click-to-Lock Target Model (eliminates jumping to background/head/clutter!)
    this.targetLock = {
      active: false,
      x: 0,
      y: 0,
      // Sampled pen barrel appearance signature (RGB + luma)
      meanR: 40,
      meanG: 40,
      meanB: 45,
      meanLum: 42,
      expectedWidthPx: 6,
      searchRadiusPx: 46, // Tight local gate around predicted pen tip
      // 17x17 zero-mean normalized cross-correlation (NCC) grayscale template around pen tip
      tplSize: 17,
      tplHalf: 8,
      tpl: new Float32Array(17 * 17),
      tplNorm: 0,
      tplReady: false,
      lostFrames: 0,
    };

    // Pre-allocated grayscale buffer for fast NCC template matching (320x240)
    this.coarseGray = new Uint8Array(size);
    this.lastFrameRgba = null;

    // Configurable parameters
    this.config = {
      mode: 'bg-sub', // 'bg-sub' | 'rod-edge' | 'motion'
      blindfoldRatio: 0.58, // Everything below 58% of frame height is BLINDFOLDED
      roiLeftRatio: 0.12,
      roiRightRatio: 0.88,
      roiTopRatio: 0.04,
      sensitivity: 28, // Foreground delta threshold (10 - 70)
      minArea: 22, // Minimum blob pixels
      maxAreaRatio: 0.16, // Tighter rejection of huge blobs (head/torso/arm)
      adaptiveBg: true,
      smoothing: 0.5, // 0 (raw) to 1 (very smooth)
      showMaskOverlay: true,
      enableHdRansac: true, // Stage-2 Coarse-to-Fine HD Sub-Pixel Edge RANSAC
    };
  }

  setConfig(partial) {
    Object.assign(this.config, partial);
    // Keep tip and shaft live filters synchronized!
    const s = Math.max(0, Math.min(1, this.config.smoothing));
    const minCutoff = 5.0 - s * 4.2;
    const beta = 0.08 - s * 0.06;
    for (const f of [this.filterX, this.filterY, this.filterUx, this.filterUy]) {
      f.minCutoff = minCutoff;
      f.beta = beta;
    }
  }

  /**
   * Dynamically match processing buffer dimensions to the incoming video aspect ratio
   * (e.g. 384x216 for 16:9 HD webcams, 320x240 for 4:3) -> eliminates 33% aspect squash!
   */
  resize(newWidth, newHeight) {
    const w = Math.max(160, Math.round(newWidth));
    const h = Math.max(120, Math.round(newHeight));
    if (w === this.width && h === this.height) return;

    this.width = w;
    this.height = h;
    const size = w * h;
    this.bgR = new Float32Array(size);
    this.bgG = new Float32Array(size);
    this.bgB = new Float32Array(size);
    this.bgVar = new Float32Array(size);
    this.calibSumR = new Float32Array(size);
    this.calibSumG = new Float32Array(size);
    this.calibSumB = new Float32Array(size);
    this.calibSumSq = new Float32Array(size);
    this.prevGray = new Uint8Array(size);
    this.motionPersist = new Float32Array(size);
    this.rawMask = new Uint8Array(size);
    this.cleanMask = new Uint8Array(size);
    this.labels = new Int32Array(size);
    this.queue = new Int32Array(size);
    this.coarseGray = new Uint8Array(size);
    this.bgReady = false;
    this.hasPrev = false;
    this.resetTrackingState();
  }

  startBackgroundCalibration(frames = 28) {
    this.calibrating = true;
    this.calibFrames = 0;
    this.calibTargetFrames = frames;
    this.calibSumR.fill(0);
    this.calibSumG.fill(0);
    this.calibSumB.fill(0);
    this.calibSumSq.fill(0);
    this.bgReady = false;
    this.resetTrackingState();
  }

  resetTrackingState() {
    this.lastTip = null;
    this.prevTip = null;
    this.velX = 0;
    this.velY = 0;
    this.missedFrames = 0;
    this.filterX.reset();
    this.filterY.reset();
    this.filterUx.reset();
    this.filterUy.reset();
    this.motionPersist.fill(0);
  }

  /**
   * Lock onto the pen at a user-clicked normalized coordinate (normX, normY)
   * on the Blindfolded Lens. Samples the pen's appearance (RGB + luma) and
   * captures a 17x17 NCC tip template so the tracker ignores faces, shoulders,
   * chairs, and room clutter!
   */
  lockTargetAtNormalized(normX, normY) {
    const cx = Math.max(8, Math.min(this.width - 9, normX * this.width));
    const blindfoldY = Math.floor(this.config.blindfoldRatio * this.height);
    const cy = Math.max(8, Math.min(blindfoldY - 4, normY * this.height));

    const lock = this.targetLock;
    lock.active = true;
    lock.x = cx;
    lock.y = cy;
    lock.lostFrames = 0;
    lock.tplReady = false;
    lock.expectedWidthPx = 6.5;

    this.lastTip = { x: cx, y: cy };
    this.prevTip = { x: cx, y: cy };
    this.velX = 0;
    this.velY = 0;
    this.missedFrames = 0;
    this.filterX.reset();
    this.filterY.reset();
    this.filterUx.reset();
    this.filterUy.reset();

    // Sample pen barrel appearance right at and slightly below the clicked top tip
    if (this.lastFrameRgba) {
      this.sampleTargetAppearance(this.lastFrameRgba, cx, cy, blindfoldY);
      this.captureTipTemplate(cx, cy, blindfoldY);
    }

    return { x: cx, y: cy, meanLum: Math.round(lock.meanLum) };
  }

  unlockTarget() {
    this.targetLock.active = false;
    this.targetLock.tplReady = false;
    this.targetLock.lostFrames = 0;
    this.resetTrackingState();
  }

  sampleTargetAppearance(rgba, cx, cy, blindfoldY) {
    const w = this.width;
    // Sample a small patch at the clicked tip and 4..14px downward along the pen barrel,
    // picking pixels with the strongest foreground contrast (or darkest/most distinct from ring)
    const ix = Math.round(cx);
    const iy = Math.round(cy);

    // Estimate local surrounding wall color from a ring 14..18px left/right of click
    let bgR = 0, bgG = 0, bgB = 0, bgN = 0;
    for (const dx of [-16, -13, 13, 16]) {
      for (const dy of [-2, 4, 10]) {
        const x = ix + dx;
        const y = iy + dy;
        if (x >= 0 && x < w && y >= 0 && y < blindfoldY) {
          const p = (y * w + x) * 4;
          bgR += rgba[p];
          bgG += rgba[p + 1];
          bgB += rgba[p + 2];
          bgN++;
        }
      }
    }
    if (bgN > 0) {
      bgR /= bgN;
      bgG /= bgN;
      bgB /= bgN;
    }

    // Collect pixels inside a tight 7x16 strip downward from click that stand out most from surrounding wall
    const candidates = [];
    for (let dy = 0; dy <= 14; dy++) {
      const y = iy + dy;
      if (y < 0 || y >= blindfoldY) continue;
      for (let dx = -3; dx <= 3; dx++) {
        const x = ix + dx;
        if (x < 0 || x >= w) continue;
        const p = (y * w + x) * 4;
        const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
        const diff = Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB);
        candidates.push({ r, g, b, diff });
      }
    }
    candidates.sort((a, b) => b.diff - a.diff);
    const take = Math.max(6, Math.min(24, Math.floor(candidates.length * 0.35)));
    let sr = 0, sg = 0, sb = 0;
    for (let i = 0; i < take; i++) {
      sr += candidates[i].r;
      sg += candidates[i].g;
      sb += candidates[i].b;
    }
    this.targetLock.meanR = sr / take;
    this.targetLock.meanG = sg / take;
    this.targetLock.meanB = sb / take;
    this.targetLock.meanLum = 0.299 * this.targetLock.meanR + 0.587 * this.targetLock.meanG + 0.114 * this.targetLock.meanB;
  }

  captureTipTemplate(cx, cy, blindfoldY) {
    const lock = this.targetLock;
    const w = this.width;
    const h = blindfoldY;
    const half = lock.tplHalf;
    const size = lock.tplSize;
    const ix = Math.round(cx);
    const iy = Math.round(cy);

    if (ix - half < 1 || ix + half >= w - 1 || iy - half < 1 || iy + half >= h - 1) return;

    let mean = 0;
    let k = 0;
    for (let dy = -half; dy <= half; dy++) {
      const rowOff = (iy + dy) * w;
      for (let dx = -half; dx <= half; dx++) {
        const v = this.coarseGray[rowOff + ix + dx];
        lock.tpl[k++] = v;
        mean += v;
      }
    }
    mean /= size * size;

    let sumSq = 0;
    for (let i = 0; i < lock.tpl.length; i++) {
      const d = lock.tpl[i] - mean;
      lock.tpl[i] = d;
      sumSq += d * d;
    }
    lock.tplNorm = Math.sqrt(sumSq);
    lock.tplReady = lock.tplNorm > 45;
  }

  /**
   * Normalized Cross-Correlation (NCC) local search around predicted (predX, predY)
   * inside the strict blindfold zone. Used as a rock-solid anchor when a target is locked!
   */
  matchTipTemplateLocal(predX, predY, radius, blindfoldY) {
    const lock = this.targetLock;
    if (!lock.tplReady || lock.tplNorm < 45) return null;

    const w = this.width;
    const half = lock.tplHalf;
    const size = lock.tplSize;
    const n = size * size;
    const gray = this.coarseGray;
    const tpl = lock.tpl;

    const minX = Math.max(half + 1, Math.floor(predX - radius));
    const maxX = Math.min(w - half - 2, Math.ceil(predX + radius));
    const minY = Math.max(half + 1, Math.floor(predY - radius));
    const maxY = Math.min(blindfoldY - half - 2, Math.ceil(predY + radius));
    if (maxX <= minX || maxY <= minY) return null;

    const evalNcc = (cx, cy) => {
      let mean = 0;
      for (let dy = -half; dy <= half; dy++) {
        const row = (cy + dy) * w + cx;
        for (let dx = -half; dx <= half; dx++) {
          mean += gray[row + dx];
        }
      }
      mean /= n;

      let dot = 0;
      let sumSq = 0;
      let k = 0;
      for (let dy = -half; dy <= half; dy++) {
        const row = (cy + dy) * w + cx;
        for (let dx = -half; dx <= half; dx++) {
          const d = gray[row + dx] - mean;
          dot += d * tpl[k++];
          sumSq += d * d;
        }
      }
      if (sumSq < 1200) return -1;
      return dot / (Math.sqrt(sumSq) * lock.tplNorm);
    };

    // Fast 2px coarse sweep, then 1px fine refinement around peak!
    let bestScore = -1;
    let bestX = predX;
    let bestY = predY;

    for (let cy = minY; cy <= maxY; cy += 2) {
      for (let cx = minX; cx <= maxX; cx += 2) {
        const s = evalNcc(cx, cy);
        if (s > bestScore) {
          bestScore = s;
          bestX = cx;
          bestY = cy;
        }
      }
    }

    const fx0 = Math.max(minX, bestX - 2);
    const fx1 = Math.min(maxX, bestX + 2);
    const fy0 = Math.max(minY, bestY - 2);
    const fy1 = Math.min(maxY, bestY + 2);
    for (let cy = fy0; cy <= fy1; cy++) {
      for (let cx = fx0; cx <= fx1; cx++) {
        const s = evalNcc(cx, cy);
        if (s > bestScore) {
          bestScore = s;
          bestX = cx;
          bestY = cy;
        }
      }
    }

    if (bestScore < 0.52) return null;
    return { x: bestX, y: bestY, score: bestScore };
  }

  getRoiBounds() {
    const w = this.width;
    const h = this.height;
    const x0 = Math.max(1, Math.min(w - 10, Math.floor(this.config.roiLeftRatio * w)));
    const x1 = Math.max(x0 + 10, Math.min(w - 1, Math.floor(this.config.roiRightRatio * w)));
    const y0 = Math.max(1, Math.min(h - 10, Math.floor(this.config.roiTopRatio * h)));
    const y1 = Math.max(y0 + 10, Math.min(h - 1, Math.floor(this.config.blindfoldRatio * h)));
    return { x0, y0, x1, y1, blindfoldY: y1 };
  }

  /**
   * Process a single RGBA ImageData frame (size width x height), with optional
   * Stage-2 Coarse-to-Fine Native-HD Sub-Pixel Edge RANSAC callback `sampleHdPatch`.
   *
   * `sampleHdPatch(cropRect)` receives `{ x, y, w, h }` strictly ABOVE the HD
   * blindfold horizon and returns `{ imageData, hdW, hdH }` for ONLY that tight crop.
   * Guarantees zero pixels below `blindfoldY` are ever read at coarse OR HD resolution.
   */
  processFrame(imageData, timestampMs, sampleHdPatch = null) {
    const tStart = performance.now();
    const data = imageData.data;
    this.lastFrameRgba = data;
    const w = this.width;
    const h = this.height;
    const { x0, y0, x1, y1, blindfoldY } = this.getRoiBounds();
    const roiPixelsTotal = (x1 - x0) * (y1 - y0);

    // Populate grayscale buffer strictly above blindfoldY (0 paper pixels read!)
    for (let y = 0; y < blindfoldY; y++) {
      const rowOff = y * w;
      for (let x = 0; x < w; x++) {
        const idx = rowOff + x;
        const p = idx << 2;
        this.coarseGray[idx] = (77 * data[p] + 150 * data[p + 1] + 29 * data[p + 2]) >> 8;
      }
    }

    // 1. Background calibration phase (only inside above-blindfold zone)
    if (this.calibrating) {
      for (let y = 0; y < blindfoldY; y++) {
        const rowOff = y * w;
        for (let x = 0; x < w; x++) {
          const idx = rowOff + x;
          const p = idx * 4;
          const r = data[p];
          const g = data[p + 1];
          const b = data[p + 2];
          this.calibSumR[idx] += r;
          this.calibSumG[idx] += g;
          this.calibSumB[idx] += b;
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          this.calibSumSq[idx] += lum * lum;
        }
      }
      this.calibFrames++;
      const progress = Math.min(1, this.calibFrames / this.calibTargetFrames);
      if (this.calibFrames >= this.calibTargetFrames) {
        const invN = 1 / this.calibFrames;
        for (let y = 0; y < blindfoldY; y++) {
          const rowOff = y * w;
          for (let x = 0; x < w; x++) {
            const idx = rowOff + x;
            const mr = this.calibSumR[idx] * invN;
            const mg = this.calibSumG[idx] * invN;
            const mb = this.calibSumB[idx] * invN;
            this.bgR[idx] = mr;
            this.bgG[idx] = mg;
            this.bgB[idx] = mb;
            const meanLum = 0.299 * mr + 0.587 * mg + 0.114 * mb;
            const variance = Math.max(9, this.calibSumSq[idx] * invN - meanLum * meanLum);
            this.bgVar[idx] = Math.sqrt(variance);
          }
        }
        this.calibrating = false;
        this.bgReady = true;
      }
      return {
        detected: false,
        calibrating: true,
        calibrationProgress: progress,
        bgReady: this.bgReady,
        roi: { x0, y0, x1, y1, blindfoldY },
        paperPixelsInspected: 0,
        foregroundPixels: 0,
      };
    }

    // Clear ROI mask
    this.rawMask.fill(0);
    this.cleanMask.fill(0);

    const mode = this.config.mode;
    const thresh = this.config.sensitivity;
    let fgCount = 0;

    // 2. Foreground segmentation strictly inside [x0..x1, y0..y1] (above blindfoldY)
    if (mode === 'bg-sub' && this.bgReady) {
      const threshScaled = thresh * 2.1;
      for (let y = y0; y < y1; y++) {
        const rowOff = y * w;
        for (let x = x0; x < x1; x++) {
          const idx = rowOff + x;
          const p = idx * 4;
          const r = data[p];
          const g = data[p + 1];
          const b = data[p + 2];
          const dr = Math.abs(r - this.bgR[idx]);
          const dg = Math.abs(g - this.bgG[idx]);
          const db = Math.abs(b - this.bgB[idx]);
          const delta = dr + dg + db;
          const adaptiveFloor = Math.min(35, this.bgVar[idx] * 2.2);
          if (delta > threshScaled + adaptiveFloor) {
            this.rawMask[idx] = 1;
            fgCount++;
          } else if (this.config.adaptiveBg) {
            // Very slow background adaptation outside foreground
            this.bgR[idx] = this.bgR[idx] * 0.996 + r * 0.004;
            this.bgG[idx] = this.bgG[idx] * 0.996 + g * 0.004;
            this.bgB[idx] = this.bgB[idx] * 0.996 + b * 0.004;
          }
        }
      }
    } else if (mode === 'rod-edge' || (mode === 'bg-sub' && !this.bgReady)) {
      // Zero-calibration plain-pen contrast/rod detector:
      // Estimates each scanline's median/trimmed luminance and looks for
      // narrow dark-or-bright vertical/slanted shafts with strong horizontal contrast.
      const rowLums = new Float32Array(x1 - x0);
      for (let y = y0; y < y1; y++) {
        const rowOff = y * w;
        let sum = 0;
        let count = 0;
        for (let x = x0; x < x1; x++) {
          const p = (rowOff + x) * 4;
          const lum = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
          rowLums[x - x0] = lum;
          sum += lum;
          count++;
        }
        const rowMean = sum / Math.max(1, count);
        // Local horizontal band contrast (pen shaft is typically 3-18px wide)
        const span = 12;
        for (let x = x0 + 2; x < x1 - 2; x++) {
          const lx = x - x0;
          const cLum = rowLums[lx];
          const leftIdx = Math.max(0, lx - span);
          const rightIdx = Math.min(rowLums.length - 1, lx + span);
          const localBg = 0.5 * (rowLums[leftIdx] + rowLums[rightIdx]);
          const localDiff = Math.abs(cLum - localBg);
          const rowDiff = Math.abs(cLum - rowMean);
          // Strong local rod contrast against both immediate sides
          const sideDiffL = Math.abs(cLum - rowLums[leftIdx]);
          const sideDiffR = Math.abs(cLum - rowLums[rightIdx]);
          if (localDiff > thresh * 0.95 && sideDiffL > thresh * 0.65 && sideDiffR > thresh * 0.65 && rowDiff > thresh * 0.55) {
            this.rawMask[rowOff + x] = 1;
            fgCount++;
          }
        }
      }
    } else if (mode === 'motion') {
      const motionThresh = Math.max(8, thresh * 0.55);
      for (let y = y0; y < y1; y++) {
        const rowOff = y * w;
        for (let x = x0; x < x1; x++) {
          const idx = rowOff + x;
          const p = idx * 4;
          const gray = (77 * data[p] + 150 * data[p + 1] + 29 * data[p + 2]) >> 8;
          if (this.hasPrev) {
            const diff = Math.abs(gray - this.prevGray[idx]);
            const decayed = this.motionPersist[idx] * 0.72;
            const nextVal = diff > motionThresh ? Math.min(1, decayed + 0.85) : decayed;
            this.motionPersist[idx] = nextVal;
            if (nextVal > 0.35) {
              this.rawMask[idx] = 1;
              fgCount++;
            }
          }
          this.prevGray[idx] = gray;
        }
      }
      this.hasPrev = true;
    }

    // 3. Fast 3x3 morphological majority filter (removes single-pixel salt & pepper noise)
    let cleanFg = 0;
    for (let y = y0 + 1; y < y1 - 1; y++) {
      const rowOff = y * w;
      for (let x = x0 + 1; x < x1 - 1; x++) {
        const idx = rowOff + x;
        const neighbors =
          this.rawMask[idx - w - 1] + this.rawMask[idx - w] + this.rawMask[idx - w + 1] +
          this.rawMask[idx - 1] + this.rawMask[idx] + this.rawMask[idx + 1] +
          this.rawMask[idx + w - 1] + this.rawMask[idx + w] + this.rawMask[idx + w + 1];
        if (neighbors >= 4) {
          this.cleanMask[idx] = 1;
          cleanFg++;
        }
      }
    }

    // 4. Connected components extraction inside ROI
    this.labels.fill(0);
    let nextLabel = 1;
    const components = [];
    const maxAllowedArea = Math.floor(roiPixelsTotal * this.config.maxAreaRatio);

    for (let y = y0 + 1; y < y1 - 1; y++) {
      const rowOff = y * w;
      for (let x = x0 + 1; x < x1 - 1; x++) {
        const startIdx = rowOff + x;
        if (this.cleanMask[startIdx] === 1 && this.labels[startIdx] === 0) {
          const label = nextLabel++;
          let qHead = 0;
          let qTail = 0;
          this.queue[qTail++] = startIdx;
          this.labels[startIdx] = label;

          let area = 0;
          let sumX = 0;
          let sumY = 0;
          let minX = x, maxX = x, minY = y, maxY = y;
          let touchesBottom = false;

          while (qHead < qTail) {
            const cur = this.queue[qHead++];
            const cy = (cur / w) | 0;
            const cx = cur - cy * w;
            area++;
            sumX += cx;
            sumY += cy;
            if (cx < minX) minX = cx;
            if (cx > maxX) maxX = cx;
            if (cy < minY) minY = cy;
            if (cy > maxY) maxY = cy;
            if (cy >= y1 - 4) touchesBottom = true;

            // 4-connected neighbors
            const n1 = cur - 1;
            const n2 = cur + 1;
            const n3 = cur - w;
            const n4 = cur + w;
            if (cx > x0 && this.cleanMask[n1] === 1 && this.labels[n1] === 0) {
              this.labels[n1] = label;
              this.queue[qTail++] = n1;
            }
            if (cx < x1 - 1 && this.cleanMask[n2] === 1 && this.labels[n2] === 0) {
              this.labels[n2] = label;
              this.queue[qTail++] = n2;
            }
            if (cy > y0 && this.cleanMask[n3] === 1 && this.labels[n3] === 0) {
              this.labels[n3] = label;
              this.queue[qTail++] = n3;
            }
            if (cy < y1 - 1 && this.cleanMask[n4] === 1 && this.labels[n4] === 0) {
              this.labels[n4] = label;
              this.queue[qTail++] = n4;
            }
          }

          if (area >= this.config.minArea && area <= maxAllowedArea) {
            components.push({
              label,
              area,
              cx: sumX / area,
              cy: sumY / area,
              minX,
              maxX,
              minY,
              maxY,
              height: maxY - minY + 1,
              width: maxX - minX + 1,
              touchesBottom,
            });
          }
        }
      }
    }

    const lock = this.targetLock;
    const predX = lock.active ? Math.max(8, Math.min(w - 9, lock.x + this.velX * 0.45)) : null;
    const predY = lock.active ? Math.max(8, Math.min(blindfoldY - 4, lock.y + this.velY * 0.45)) : null;
    const gateRadius = lock.active ? (lock.lostFrames > 8 ? 64 : lock.searchRadiusPx) : Infinity;

    // 5. Score each component to pick the actual pen shaft (strictly rejecting heads/shoulders/clutter)
    let bestComp = null;
    let bestScore = -Infinity;
    let bestPca = null;

    for (const comp of components) {
      // Fast spatial rejection when Target Lock is active (cannot jump across the room!)
      if (lock.active) {
        const clampedX = Math.max(comp.minX, Math.min(comp.maxX, predX));
        const clampedY = Math.max(comp.minY, Math.min(comp.maxY, predY));
        if (Math.hypot(clampedX - predX, clampedY - predY) > gateRadius + 14) continue;
      }

      const pca = this.analyzePenComponent(comp);
      if (!pca) continue;

      // Hard geometric pen-barrel filters (eliminates heads, shoulders, lamps, curtains!)
      if (pca.thicknessPx > 22) continue;
      if (pca.elongation < (lock.active ? 1.65 : 2.15)) continue;
      if (pca.lengthPx < (lock.active ? 10 : 14)) continue;

      // Hard distance gate from predicted locked pen top
      let distToLock = 0;
      if (lock.active) {
        distToLock = Math.hypot(pca.tipX - predX, pca.tipY - predY);
        if (distToLock > gateRadius) continue;
      }

      // Appearance similarity check when Target Lock is active
      let colorPenalty = 0;
      if (lock.active) {
        const sx = Math.max(0, Math.min(w - 1, Math.round(pca.tipX + pca.ux * 7)));
        const sy = Math.max(0, Math.min(blindfoldY - 1, Math.round(pca.tipY + pca.uy * 7)));
        const p = (sy * w + sx) * 4;
        const cDiff =
          Math.abs(data[p] - lock.meanR) +
          Math.abs(data[p + 1] - lock.meanG) +
          Math.abs(data[p + 2] - lock.meanB);
        // Reject dramatically different colors (e.g. bright face/shirt vs dark pen)
        if (cDiff > 210) continue;
        colorPenalty = cDiff * 0.22;
      }

      const elongation = Math.min(14, pca.elongation);
      let score = elongation * 18 + Math.min(85, pca.lengthPx) * 0.95;
      if (comp.touchesBottom) score += 55;
      if (Math.abs(pca.angleDeg) < 68) score += 22;
      if (pca.thicknessPx > 14) score -= (pca.thicknessPx - 14) * 5.0;

      if (lock.active) {
        score -= distToLock * 2.4 + colorPenalty;
      } else if (this.lastTip && this.missedFrames < 10) {
        const dist = Math.hypot(pca.tipX - this.lastTip.x, pca.tipY - this.lastTip.y);
        if (dist > 78) score -= 90;
        score -= dist * 1.1;
      }

      if (score > bestScore) {
        bestScore = score;
        bestComp = comp;
        bestPca = pca;
      }
    }

    // 5b. Target-Lock NCC Fallback: if user clicked to lock the pen and foreground mask missed it
    // (e.g., uncalibrated background or lighting shift), track the pen tip directly via NCC template!
    let usedNccFallback = false;
    if ((!bestComp || !bestPca) && lock.active) {
      const ncc = this.matchTipTemplateLocal(predX, predY, Math.min(34, gateRadius * 0.75), blindfoldY);
      if (ncc) {
        usedNccFallback = true;
        const synthMinX = Math.max(1, Math.floor(ncc.x - 16));
        const synthMaxX = Math.min(w - 2, Math.ceil(ncc.x + 16));
        const synthMinY = Math.max(1, Math.floor(ncc.y - 4));
        const synthMaxY = Math.min(blindfoldY - 1, Math.ceil(ncc.y + 42));
        bestComp = {
          label: -99,
          minX: synthMinX,
          maxX: synthMaxX,
          minY: synthMinY,
          maxY: synthMaxY,
          touchesBottom: synthMaxY >= blindfoldY - 5,
        };
        const prevUx = this.filterUx.xPrev ?? 0;
        const prevUy = this.filterUy.xPrev ?? 1;
        const pm = Math.hypot(prevUx, prevUy) || 1;
        let ux = prevUx / pm;
        let uy = Math.max(0.25, prevUy / pm);
        const um = Math.hypot(ux, uy) || 1;
        ux /= um;
        uy /= um;
        bestPca = {
          tipX: ncc.x,
          tipY: ncc.y,
          baseX: ncc.x + ux * 36,
          baseY: Math.min(blindfoldY - 1, ncc.y + uy * 36),
          ux,
          uy,
          lengthPx: 36,
          thicknessPx: lock.expectedWidthPx,
          elongation: 5.0,
          angleDeg: Math.atan2(ux, uy) * (180 / Math.PI),
        };
      }
    }

    if (!bestComp || !bestPca) {
      this.missedFrames++;
      if (lock.active) {
        lock.lostFrames++;
        this.velX *= 0.6;
        this.velY *= 0.6;
      } else if (this.missedFrames > 14) {
        this.lastTip = null;
      }
      return {
        detected: false,
        calibrating: false,
        bgReady: this.bgReady,
        targetLocked: lock.active,
        lockGate: lock.active ? { x: predX, y: predY, radius: gateRadius, lost: true } : null,
        roi: { x0, y0, x1, y1, blindfoldY },
        paperPixelsInspected: 0,
        foregroundPixels: cleanFg,
        componentCount: components.length,
        mask: this.cleanMask,
      };
    }

    // 6. Optional Stage-2 Coarse-to-Fine Native-HD Sub-Pixel Edge RANSAC Refinement!
    let finalTipX = bestPca.tipX;
    let finalTipY = bestPca.tipY;
    let finalUx = bestPca.ux;
    let finalUy = bestPca.uy;
    let hdRefined = false;
    let ransacInlierPct = 0;
    let barrelWidthHdPx = 0;

    if (this.config.enableHdRansac && typeof sampleHdPatch === 'function') {
      const refined = this.refineWithHdEdgeRansac(bestComp, bestPca, sampleHdPatch);
      if (refined) {
        finalTipX = refined.tipX;
        finalTipY = refined.tipY;
        finalUx = refined.ux;
        finalUy = refined.uy;
        hdRefined = true;
        ransacInlierPct = refined.inlierPct;
        barrelWidthHdPx = refined.barrelWidthHdPx;
      }
    }

    // 7. Smooth tip & shaft vector with One-Euro filter
    const tSec = timestampMs / 1000;
    const smoothX = this.filterX.filter(finalTipX, tSec);
    const smoothY = this.filterY.filter(finalTipY, tSec);
    let smoothUx = this.filterUx.filter(finalUx, tSec);
    let smoothUy = this.filterUy.filter(finalUy, tSec);
    const uMag = Math.hypot(smoothUx, smoothUy) || 1;
    smoothUx /= uMag;
    smoothUy /= uMag;

    // Update velocity & locked target anchor smoothly
    if (this.lastTip) {
      const rawVx = smoothX - this.lastTip.x;
      const rawVy = smoothY - this.lastTip.y;
      this.velX = this.velX * 0.55 + Math.max(-18, Math.min(18, rawVx)) * 0.45;
      this.velY = this.velY * 0.55 + Math.max(-18, Math.min(18, rawVy)) * 0.45;
    }
    this.prevTip = this.lastTip;
    this.lastTip = { x: smoothX, y: smoothY };
    this.missedFrames = 0;

    if (lock.active) {
      lock.x = smoothX;
      lock.y = smoothY;
      lock.lostFrames = 0;
      if (hdRefined && barrelWidthHdPx > 0) {
        lock.expectedWidthPx = lock.expectedWidthPx * 0.9 + (barrelWidthHdPx * 0.25) * 0.1;
      }
      // Refresh NCC tip template gently when HD RANSAC has a strong lock
      if (!usedNccFallback && hdRefined && ransacInlierPct >= 70) {
        this.captureTipTemplate(smoothX, smoothY, blindfoldY);
      }
    }

    // Confidence metric (0-100)
    const elongScore = Math.min(1, (bestPca.elongation - 1.3) / 4.5);
    const lenScore = Math.min(1, bestPca.lengthPx / 28);
    const bottomBonus = bestComp.touchesBottom ? 0.15 : 0;
    const hdBonus = hdRefined ? 0.1 : 0;
    const confidence = Math.round(
      Math.max(10, Math.min(100, (0.45 * elongScore + 0.32 * lenScore + bottomBonus + hdBonus) * 100))
    );

    const computeMs = performance.now() - tStart;

    return {
      detected: true,
      calibrating: false,
      bgReady: this.bgReady,
      targetLocked: lock.active,
      usedNccFallback,
      lockGate: lock.active ? { x: smoothX, y: smoothY, radius: lock.searchRadiusPx, lost: false } : null,
      roi: { x0, y0, x1, y1, blindfoldY },
      paperPixelsInspected: 0,
      foregroundPixels: cleanFg,
      componentCount: components.length,
      mask: this.cleanMask,
      winningLabel: bestComp.label,
      rawTip: { x: finalTipX, y: finalTipY },
      isoRawTip: { x: finalTipX / w, y: finalTipY / w },
      rawShaftDown: { x: finalUx, y: finalUy },
      tip: { x: smoothX, y: smoothY },
      // Normalized [0..1] inside full frame
      tipNorm: { x: smoothX / w, y: smoothY / h },
      // Unit vector pointing DOWNWARD along the pen shaft (toward the hidden nib!)
      shaftDown: { x: smoothUx, y: smoothUy },
      basePoint: { x: bestPca.baseX, y: bestPca.baseY },
      angleDeg: Math.atan2(smoothUx, smoothUy) * (180 / Math.PI),
      shaftLengthPx: bestPca.lengthPx,
      shaftThicknessPx: bestPca.thicknessPx,
      elongation: bestPca.elongation,
      confidence,
      hdRefined,
      ransacInlierPct,
      barrelWidthHdPx,
      computeMs,
      bbox: {
        minX: bestComp.minX,
        minY: bestComp.minY,
        maxX: bestComp.maxX,
        maxY: bestComp.maxY,
      },
    };
  }

  /**
   * Stage-2 Coarse-to-Fine Native-HD Sub-Pixel Edge-Centering + RANSAC Rigid-Rod Fitter.
   *
   * Operates ONLY on a tiny cropped patch around the coarse pen shaft (strictly above
   * the HD blindfold horizon, <= 220x260 px) using pre-allocated TypedArrays (zero GC):
   *   1. Scans horizontal luminance gradients across a tight corridor around the coarse axis.
   *   2. Finds opposing left/right barrel edges with parabolic sub-pixel peak interpolation.
   *   3. Runs deterministic stratified RANSAC to reject clips, glare, shadows, or knuckles.
   *   4. Polishes the exact shaft axis via closed-form 2D orthogonal regression on inliers.
   *   5. Walks up the fitted centerline ray to locate the sub-pixel top cap extremity.
   */
  refineWithHdEdgeRansac(comp, pca, sampleHdPatch) {
    // Request a tight HD patch around the coarse pen bounding box (strictly above blindfold!)
    const padX = 12;
    const padTop = 10;
    const padBot = 6;
    const cx0 = Math.max(0, comp.minX - padX);
    const cy0 = Math.max(0, comp.minY - padTop);
    const cx1 = Math.min(this.width, comp.maxX + padX);
    const blindfoldCoarseY = Math.floor(this.config.blindfoldRatio * this.height);
    const cy1 = Math.min(blindfoldCoarseY, comp.maxY + padBot);

    if (cx1 - cx0 < 8 || cy1 - cy0 < 12) return null;

    const patch = sampleHdPatch({
      normX: cx0 / this.width,
      normY: cy0 / this.height,
      normW: (cx1 - cx0) / this.width,
      normH: (cy1 - cy0) / this.height,
      blindfoldRatio: this.config.blindfoldRatio,
      maxW: this.maxPatchW,
      maxH: this.maxPatchH,
    });

    if (!patch || !patch.imageData) return null;

    const { imageData, srcX, srcY, srcW, srcH, hdW, hdH } = patch;
    const pw = imageData.width;
    const ph = imageData.height;
    if (pw < 16 || ph < 20 || pw > this.maxPatchW || ph > this.maxPatchH) return null;

    const scaleToPatchX = pw / srcW;
    const scaleToPatchY = ph / srcH;
    const coarseToPatchX = (x) => ((x / this.width) * hdW - srcX) * scaleToPatchX;
    const coarseToPatchY = (y) => ((y / this.height) * hdH - srcY) * scaleToPatchY;

    // 1. Convert tight HD patch to grayscale in pre-allocated buffer (integer luma)
    const rgba = imageData.data;
    const gray = this.hdGray;
    const totalPx = pw * ph;
    for (let i = 0; i < totalPx; i++) {
      const p = i << 2;
      gray[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
    }

    // Coarse shaft line in patch coordinates
    const pTipX = coarseToPatchX(pca.tipX);
    const pTipY = coarseToPatchY(pca.tipY);
    const pBaseX = coarseToPatchX(pca.baseX);
    const pBaseY = coarseToPatchY(pca.baseY);
    const dLineY = Math.max(1, pBaseY - pTipY);
    const slopeXPerY = (pBaseX - pTipX) / dLineY;

    // Expected barrel width in HD patch pixels
    const hdScaleAvg = (hdW / this.width) * scaleToPatchX;
    const minBarrelW = Math.max(3.5, 2.2 * hdScaleAvg);
    const maxBarrelW = Math.min(pw * 0.65, Math.max(22, pca.thicknessPx * hdScaleAvg * 1.9));
    const searchHalfCorridor = Math.min(Math.floor(pw * 0.45), Math.max(18, Math.ceil(maxBarrelW * 1.15)));

    // 2. Scan rows along the coarse pen shaft for opposing sub-pixel left & right barrel edges
    const yStart = Math.max(2, Math.floor(pTipY + 3));
    const yEnd = Math.min(ph - 3, Math.ceil(pBaseY - 2));
    const gx = this.hdGx;
    let sampleCount = 0;

    for (let y = yStart; y <= yEnd; y++) {
      const predX = pTipX + (y - pTipY) * slopeXPerY;
      const sx0 = Math.max(2, Math.floor(predX - searchHalfCorridor));
      const sx1 = Math.min(pw - 3, Math.ceil(predX + searchHalfCorridor));
      if (sx1 - sx0 < 6) continue;

      const rowPrev = (y - 1) * pw;
      const rowCur = y * pw;
      const rowNext = (y + 1) * pw;

      // 3-row smoothed Sobel horizontal gradient gx (kills sensor noise cleanly!)
      let maxAbsG = 0;
      for (let x = sx0; x <= sx1; x++) {
        const g =
          (gray[rowPrev + x + 1] - gray[rowPrev + x - 1]) +
          2 * (gray[rowCur + x + 1] - gray[rowCur + x - 1]) +
          (gray[rowNext + x + 1] - gray[rowNext + x - 1]);
        gx[x] = g;
        const ag = Math.abs(g);
        if (ag > maxAbsG) maxAbsG = ag;
      }

      if (maxAbsG < 28) continue; // Flat row (no edge contrast)

      // Find strongest negative-gradient peak and strongest positive-gradient peak
      // (a dark pen on light wall has left edge < 0, right edge > 0; bright pen on dark wall is opposite)
      let bestNegX = -1, bestNegVal = 0;
      let bestPosX = -1, bestPosVal = 0;

      for (let x = sx0 + 1; x <= sx1 - 1; x++) {
        const v = gx[x];
        if (v < bestNegVal && v <= gx[x - 1] && v <= gx[x + 1]) {
          bestNegVal = v;
          bestNegX = x;
        }
        if (v > bestPosVal && v >= gx[x - 1] && v >= gx[x + 1]) {
          bestPosVal = v;
          bestPosX = x;
        }
      }

      if (bestNegX < 0 || bestPosX < 0) continue;

      const leftIdx = bestNegX < bestPosX ? bestNegX : bestPosX;
      const rightIdx = bestNegX < bestPosX ? bestPosX : bestNegX;
      const rawWidth = rightIdx - leftIdx;
      if (rawWidth < minBarrelW || rawWidth > maxBarrelW) continue;

      // Require balanced edge strength (rejects one-sided shadows!)
      const lMag = Math.abs(gx[leftIdx]);
      const rMag = Math.abs(gx[rightIdx]);
      if (Math.min(lMag, rMag) < Math.max(22, Math.max(lMag, rMag) * 0.32)) continue;

      // Parabolic sub-pixel peak refinement on BOTH edges
      const refineSub = (idx) => {
        const a = Math.abs(gx[idx - 1]);
        const b = Math.abs(gx[idx]);
        const c = Math.abs(gx[idx + 1]);
        const denom = 2 * (a - 2 * b + c);
        if (Math.abs(denom) < 1e-4) return idx;
        const delta = Math.max(-0.5, Math.min(0.5, (a - c) / denom));
        return idx + delta;
      };

      const leftSub = refineSub(leftIdx);
      const rightSub = refineSub(rightIdx);
      const centerX = 0.5 * (leftSub + rightSub);
      const widthPx = rightSub - leftSub;

      // Reject centers wildly off the coarse shaft corridor
      if (Math.abs(centerX - predX) > searchHalfCorridor * 0.78) continue;

      this.sampleX[sampleCount] = centerX;
      this.sampleY[sampleCount] = y;
      this.sampleW[sampleCount] = widthPx;
      sampleCount++;
    }

    if (sampleCount < 10) return null;

    // Median barrel width (used as an extra RANSAC inlier consistency check to reject clips/knuckles)
    const widthCopy = Array.from(this.sampleW.subarray(0, sampleCount)).sort((a, b) => a - b);
    const medianW = widthCopy[widthCopy.length >> 1];

    // 3. Deterministic Stratified RANSAC Rigid-Rod Line Fitting (zero random jitter!)
    const half = sampleCount >> 1;
    const inlierDistThresh = 1.25; // Tight sub-pixel inlier band in HD patch pixels
    const widthTol = Math.max(2.2, medianW * 0.36);

    let bestInlierCount = 0;
    const strideA = Math.max(1, Math.floor(half / 6));
    const strideB = Math.max(1, Math.floor((sampleCount - half) / 6));

    for (let i = 0; i < half; i += strideA) {
      for (let j = half; j < sampleCount; j += strideB) {
        const ax = this.sampleX[i];
        const ay = this.sampleY[i];
        const dx = this.sampleX[j] - ax;
        const dy = this.sampleY[j] - ay;
        const len = Math.hypot(dx, dy);
        if (len < 6) continue;

        // Unit normal perpendicular to candidate line
        const nx = -dy / len;
        const ny = dx / len;

        let count = 0;
        for (let k = 0; k < sampleCount; k++) {
          const perpDist = Math.abs((this.sampleX[k] - ax) * nx + (this.sampleY[k] - ay) * ny);
          const wDiff = Math.abs(this.sampleW[k] - medianW);
          if (perpDist <= inlierDistThresh && wDiff <= widthTol) {
            this.inlierFlags[k] = 1;
            count++;
          } else {
            this.inlierFlags[k] = 0;
          }
        }

        if (count > bestInlierCount) {
          bestInlierCount = count;
          this.bestInliers.set(this.inlierFlags.subarray(0, sampleCount));
        }
      }
    }

    if (bestInlierCount < Math.max(7, Math.floor(sampleCount * 0.42))) return null;

    // 4. Closed-form 2D Total Least Squares (orthogonal regression) over ONLY the RANSAC inliers
    let mx = 0, my = 0;
    for (let k = 0; k < sampleCount; k++) {
      if (this.bestInliers[k]) {
        mx += this.sampleX[k];
        my += this.sampleY[k];
      }
    }
    mx /= bestInlierCount;
    my /= bestInlierCount;

    let cxx = 0, cyy = 0, cxy = 0;
    let minInlierProj = Infinity;
    for (let k = 0; k < sampleCount; k++) {
      if (this.bestInliers[k]) {
        const dx = this.sampleX[k] - mx;
        const dy = this.sampleY[k] - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
      }
    }

    const trace = cxx + cyy;
    const diff = cxx - cyy;
    const disc = Math.sqrt(diff * diff + 4 * cxy * cxy);
    const lambda1 = 0.5 * (trace + disc);
    let ux, uy;
    if (Math.abs(cxy) > 1e-6) {
      ux = lambda1 - cyy;
      uy = cxy;
    } else if (cxx >= cyy) {
      ux = 1;
      uy = 0;
    } else {
      ux = 0;
      uy = 1;
    }
    const uLen = Math.hypot(ux, uy) || 1;
    ux /= uLen;
    uy /= uLen;
    // Point downward toward hidden writing nib
    if (uy < 0) {
      ux = -ux;
      uy = -uy;
    }

    // Find topmost inlier along fitted axis
    for (let k = 0; k < sampleCount; k++) {
      if (this.bestInliers[k]) {
        const proj = (this.sampleX[k] - mx) * ux + (this.sampleY[k] - my) * uy;
        if (proj < minInlierProj) minInlierProj = proj;
      }
    }

    // 5. Walk along fitted centerline upward past topmost inlier to locate exact sub-pixel top cap!
    // Sample bilinear luminance along the shaft ray inside the pen vs. just above the cap.
    const sampleGray = (fx, fy) => {
      const ix = Math.floor(fx);
      const iy = Math.floor(fy);
      if (ix < 0 || iy < 0 || ix >= pw - 1 || iy >= ph - 1) return -1;
      const tx = fx - ix;
      const ty = fy - iy;
      const idx = iy * pw + ix;
      const top = gray[idx] * (1 - tx) + gray[idx + 1] * tx;
      const bot = gray[idx + pw] * (1 - tx) + gray[idx + pw + 1] * tx;
      return top * (1 - ty) + bot * ty;
    };

    // Average luminance inside the pen shaft near top vs. background 10px past coarse tip
    let shaftLumSum = 0, shaftLumN = 0;
    for (let s = 3; s <= 12; s++) {
      const val = sampleGray(mx + (minInlierProj + s) * ux, my + (minInlierProj + s) * uy);
      if (val >= 0) {
        shaftLumSum += val;
        shaftLumN++;
      }
    }
    const shaftLum = shaftLumN > 0 ? shaftLumSum / shaftLumN : 60;

    // Scan upward from (minInlierProj + 2) to (minInlierProj - 22) in 0.5px steps
    // Find the peak longitudinal intensity transition (the exact physical top edge of the pen!)
    let bestCapProj = minInlierProj;
    let bestCapGrad = 0;
    const scanFrom = minInlierProj + 2;
    const scanTo = minInlierProj - 20;

    for (let proj = scanFrom; proj >= scanTo; proj -= 0.5) {
      const vBelow = sampleGray(mx + (proj + 1.5) * ux, my + (proj + 1.5) * uy);
      const vAbove = sampleGray(mx + (proj - 1.5) * ux, my + (proj - 1.5) * uy);
      if (vBelow < 0 || vAbove < 0) break;
      const grad = Math.abs(vAbove - vBelow);
      // Confirm below point still looks like the shaft
      if (Math.abs(vBelow - shaftLum) < 42 && grad > bestCapGrad) {
        bestCapGrad = grad;
        bestCapProj = proj;
      }
    }

    const capPatchX = mx + bestCapProj * ux;
    const capPatchY = my + bestCapProj * uy;

    // Map HD patch coordinates & unit vector back to 320x240 canonical camera coordinates
    const hdTipX = srcX + capPatchX / scaleToPatchX;
    const hdTipY = srcY + capPatchY / scaleToPatchY;
    const coarseTipX = (hdTipX / hdW) * this.width;
    const coarseTipY = (hdTipY / hdH) * this.height;

    // Convert HD patch direction vector into 320x240 camera space (respecting aspect ratio)
    let cUx = (ux / scaleToPatchX) * (this.width / hdW);
    let cUy = (uy / scaleToPatchY) * (this.height / hdH);
    const cUMag = Math.hypot(cUx, cUy) || 1;
    cUx /= cUMag;
    cUy /= cUMag;

    // Sanity guard: refined tip must stay close to coarse PCA tip (never jump to background noise)
    if (Math.hypot(coarseTipX - pca.tipX, coarseTipY - pca.tipY) > 14) return null;

    return {
      tipX: coarseTipX,
      tipY: coarseTipY,
      ux: cUx,
      uy: cUy,
      inlierPct: Math.round((bestInlierCount / sampleCount) * 100),
      barrelWidthHdPx: Number((medianW / scaleToPatchX).toFixed(1)),
    };
  }

  /**
   * 2D Principal Component Analysis on a connected component to recover:
   * - Pen shaft principal axis (pointing downward toward hidden writing tip)
   * - Sub-pixel very-top extremity of the pen (averaging top cluster along shaft)
   * - Shaft thickness & elongation ratio
   */
  analyzePenComponent(comp) {
    const w = this.width;
    const label = comp.label;

    // Focus PCA on the upper portion of the blob (in case knuckles peek at bottom edge)
    const upperCapY = Math.min(comp.maxY, comp.minY + Math.max(48, Math.floor(comp.height * 0.85)));

    let count = 0;
    let sumX = 0;
    let sumY = 0;

    for (let y = comp.minY; y <= upperCapY; y++) {
      const rowOff = y * w;
      for (let x = comp.minX; x <= comp.maxX; x++) {
        if (this.labels[rowOff + x] === label) {
          sumX += x;
          sumY += y;
          count++;
        }
      }
    }
    if (count < 8) return null;

    const mx = sumX / count;
    const my = sumY / count;

    let cxx = 0;
    let cyy = 0;
    let cxy = 0;
    for (let y = comp.minY; y <= upperCapY; y++) {
      const rowOff = y * w;
      for (let x = comp.minX; x <= comp.maxX; x++) {
        if (this.labels[rowOff + x] === label) {
          const dx = x - mx;
          const dy = y - my;
          cxx += dx * dx;
          cyy += dy * dy;
          cxy += dx * dy;
        }
      }
    }
    cxx /= count;
    cyy /= count;
    cxy /= count;

    // Eigenvalues of 2x2 symmetric covariance matrix
    const trace = cxx + cyy;
    const diff = cxx - cyy;
    const disc = Math.sqrt(diff * diff + 4 * cxy * cxy);
    const lambda1 = Math.max(1e-4, 0.5 * (trace + disc));
    const lambda2 = Math.max(0.25, 0.5 * (trace - disc));

    // Principal eigenvector (along pen shaft)
    let ux, uy;
    if (Math.abs(cxy) > 1e-6) {
      ux = lambda1 - cyy;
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

    // Orient unit vector (ux, uy) to point DOWNWARD (positive Y, toward hidden paper/nib)
    if (uy < 0) {
      ux = -ux;
      uy = -uy;
    }

    // Project pixels along the shaft axis to locate exact top extremity (minimum projection)
    let minProj = Infinity;
    let maxProj = -Infinity;
    for (let y = comp.minY; y <= upperCapY; y++) {
      const rowOff = y * w;
      for (let x = comp.minX; x <= comp.maxX; x++) {
        if (this.labels[rowOff + x] === label) {
          const proj = (x - mx) * ux + (y - my) * uy;
          if (proj < minProj) minProj = proj;
          if (proj > maxProj) maxProj = proj;
        }
      }
    }

    const lengthPx = Math.max(1, maxProj - minProj);
    const thicknessPx = 4 * Math.sqrt(lambda2);
    const elongation = Math.sqrt(lambda1 / lambda2);

    // Sub-pixel top tip: average pixels within the topmost 4.5px slice along the principal axis
    const tipSliceBand = Math.min(5.5, Math.max(2.5, lengthPx * 0.08));
    let tipSumX = 0;
    let tipSumY = 0;
    let tipCount = 0;

    for (let y = comp.minY; y <= upperCapY; y++) {
      const rowOff = y * w;
      for (let x = comp.minX; x <= comp.maxX; x++) {
        if (this.labels[rowOff + x] === label) {
          const proj = (x - mx) * ux + (y - my) * uy;
          if (proj <= minProj + tipSliceBand) {
            tipSumX += x;
            tipSumY += y;
            tipCount++;
          }
        }
      }
    }

    const tipX = tipCount > 0 ? tipSumX / tipCount : mx + minProj * ux;
    const tipY = tipCount > 0 ? tipSumY / tipCount : my + minProj * uy;
    const baseX = mx + maxProj * ux;
    const baseY = my + maxProj * uy;
    const angleDeg = Math.atan2(ux, uy) * (180 / Math.PI);

    return {
      tipX,
      tipY,
      baseX,
      baseY,
      ux,
      uy,
      lengthPx,
      thicknessPx,
      elongation,
      angleDeg,
    };
  }
}
