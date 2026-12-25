/**
 * Multi-Line Passage Rigid-Body Plain-Pen Physics Simulator
 *
 * Simulates a writer writing full multi-line sentences and passages on a hidden
 * desk below an opaque blindfold barrier, including realistic pen lifts between
 * letters/words AND physical right-to-left carriage returns between lines.
 *
 * Outputs ONLY synthetic camera pixels fed into the exact same blindfolded
 * PlainPenVisionEngine used for live webcam video.
 */

const GLYPHS = {
  A: [[[0, 1], [0.5, 0], [1, 1]], [[0.22, 0.65], [0.78, 0.65]]],
  B: [[[0, 0], [0, 1]], [[0, 0], [0.7, 0], [0.9, 0.15], [0.9, 0.35], [0.7, 0.5], [0, 0.5]], [[0, 0.5], [0.75, 0.5], [0.95, 0.65], [0.95, 0.85], [0.75, 1], [0, 1]]],
  C: [[[0.95, 0.18], [0.65, 0], [0.25, 0.05], [0, 0.35], [0, 0.65], [0.25, 0.95], [0.65, 1], [0.95, 0.82]]],
  D: [[[0, 0], [0, 1]], [[0, 0], [0.6, 0], [0.95, 0.25], [0.95, 0.75], [0.6, 1], [0, 1]]],
  E: [[[0.9, 0], [0, 0], [0, 1], [0.9, 1]], [[0, 0.5], [0.72, 0.5]]],
  F: [[[0.9, 0], [0, 0], [0, 1]], [[0, 0.48], [0.72, 0.48]]],
  G: [[[0.95, 0.2], [0.65, 0], [0.2, 0.08], [0, 0.45], [0.1, 0.85], [0.5, 1], [0.92, 0.88], [0.92, 0.55], [0.55, 0.55]]],
  H: [[[0, 0], [0, 1]], [[0.9, 0], [0.9, 1]], [[0, 0.5], [0.9, 0.5]]],
  I: [[[0.18, 0], [0.82, 0]], [[0.5, 0], [0.5, 1]], [[0.18, 1], [0.82, 1]]],
  J: [[[0.85, 0], [0.85, 0.75], [0.65, 1], [0.25, 1], [0.05, 0.78]]],
  K: [[[0, 0], [0, 1]], [[0.9, 0], [0.05, 0.52], [0.92, 1]]],
  L: [[[0.1, 0], [0.1, 1], [0.9, 1]]],
  M: [[[0, 1], [0, 0], [0.5, 0.6], [1, 0], [1, 1]]],
  N: [[[0, 1], [0, 0], [0.9, 1], [0.9, 0]]],
  O: [[[0.5, 0], [0.15, 0.12], [0, 0.5], [0.15, 0.88], [0.5, 1], [0.85, 0.88], [1, 0.5], [0.85, 0.12], [0.5, 0]]],
  P: [[[0, 1], [0, 0], [0.7, 0], [0.95, 0.18], [0.95, 0.38], [0.7, 0.54], [0, 0.54]]],
  Q: [[[0.5, 0], [0.15, 0.12], [0, 0.5], [0.15, 0.88], [0.5, 1], [0.85, 0.88], [1, 0.5], [0.85, 0.12], [0.5, 0]], [[0.6, 0.7], [1, 1.05]]],
  R: [[[0, 1], [0, 0], [0.7, 0], [0.92, 0.18], [0.92, 0.38], [0.7, 0.52], [0, 0.52]], [[0.45, 0.52], [0.95, 1]]],
  S: [[[0.9, 0.15], [0.6, 0], [0.2, 0.06], [0.05, 0.25], [0.22, 0.44], [0.78, 0.56], [0.95, 0.76], [0.75, 0.96], [0.3, 1], [0.05, 0.85]]],
  T: [[[0, 0], [1, 0]], [[0.5, 0], [0.5, 1]]],
  U: [[[0.05, 0], [0.05, 0.75], [0.28, 1], [0.72, 1], [0.95, 0.75], [0.95, 0]]],
  V: [[[0, 0], [0.5, 1], [1, 0]]],
  W: [[[0, 0], [0.22, 1], [0.5, 0.42], [0.78, 1], [1, 0]]],
  X: [[[0, 0], [0.95, 1]], [[0.95, 0], [0, 1]]],
  Y: [[[0, 0], [0.5, 0.52], [1, 0]], [[0.5, 0.52], [0.5, 1]]],
  Z: [[[0, 0], [0.95, 0], [0, 1], [0.95, 1]]],
  '0': [[[0.5, 0], [0.15, 0.15], [0.05, 0.5], [0.15, 0.85], [0.5, 1], [0.85, 0.85], [0.95, 0.5], [0.85, 0.15], [0.5, 0]]],
  '1': [[[0.25, 0.18], [0.55, 0], [0.55, 1]], [[0.2, 1], [0.9, 1]]],
  '2': [[[0.1, 0.22], [0.45, 0], [0.85, 0.15], [0.88, 0.38], [0.08, 1], [0.92, 1]]],
  '3': [[[0.1, 0.12], [0.55, 0], [0.9, 0.2], [0.82, 0.44], [0.42, 0.5]], [[0.42, 0.5], [0.86, 0.58], [0.92, 0.82], [0.55, 1], [0.1, 0.88]]],
  '4': [[[0.72, 1], [0.72, 0], [0.08, 0.68], [0.95, 0.68]]],
  '5': [[[0.88, 0], [0.15, 0], [0.12, 0.45], [0.65, 0.42], [0.92, 0.62], [0.85, 0.9], [0.45, 1], [0.1, 0.88]]],
  '6': [[[0.82, 0.08], [0.4, 0], [0.1, 0.35], [0.1, 0.8], [0.45, 1], [0.85, 0.85], [0.85, 0.55], [0.45, 0.45], [0.1, 0.6]]],
  '7': [[[0.08, 0], [0.92, 0], [0.35, 1]]],
  '8': [[[0.5, 0.48], [0.18, 0.32], [0.22, 0.08], [0.5, 0], [0.78, 0.08], [0.82, 0.32], [0.5, 0.48], [0.12, 0.68], [0.18, 0.94], [0.5, 1], [0.82, 0.94], [0.88, 0.68], [0.5, 0.48]]],
  '9': [[[0.88, 0.35], [0.55, 0.52], [0.15, 0.38], [0.15, 0.12], [0.55, 0], [0.88, 0.18], [0.88, 0.72], [0.65, 1], [0.22, 0.94]]],
};

export { GLYPHS };

/**
 * Wrap long freeform text into clean notebook lines (max ~15 chars per line)
 * while respecting explicit line breaks.
 */
function wrapPassageText(rawText, maxCharsPerLine = 15) {
  const paragraphs = (rawText || 'TRACK ONLY THE TOP\nNEVER THE PAPER')
    .toUpperCase()
    .replace(/[^A-Z0-9 \n]/g, '')
    .split('\n');

  const lines = [];
  for (const para of paragraphs) {
    const words = para.trim().split(/\s+/).filter(Boolean);
    if (words.length === 0) continue;
    let cur = '';
    for (const w of words) {
      if (!cur) {
        cur = w;
      } else if (cur.length + 1 + w.length <= maxCharsPerLine) {
        cur += ' ' + w;
      } else {
        lines.push(cur);
        cur = w;
      }
    }
    if (cur) lines.push(cur);
  }
  return lines.length > 0 ? lines : ['TRACK ONLY TOP'];
}

export class SyntheticPenSimulator {
  constructor(width = 320, height = 240) {
    this.width = width;
    this.height = height;
    this.canvas = document.createElement('canvas');
    this.canvas.width = width;
    this.canvas.height = height;
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });

    this.bgCanvas = document.createElement('canvas');
    this.bgCanvas.width = width;
    this.bgCanvas.height = height;
    this.buildStaticWall();

    this.active = false;
    this.phase = 'idle'; // 'idle' | 'bg-blank' | 'writing' | 'done'
    this.path = [];
    this.passage = 'TRACK ONLY THE TOP\nNEVER THE PAPER';
    this.wrappedLines = [];
    this.penLength3D = 230;
    this.penLengthPx = 114;
    this.gripRatio = 0.43;
    this.speedPtsPerFrame = 1.65;
    this.cursorFloat = 0;

    // Cache last pose for on-demand Native-HD (1280x960 4:3) tight-patch rendering
    this.lastPose = null;
    this.hdW = width * 4;
    this.hdH = height * 4;
    this.hdPatchCanvas = document.createElement('canvas');
    this.hdPatchCanvas.width = 220;
    this.hdPatchCanvas.height = 260;
    this.hdPatchCtx = this.hdPatchCanvas.getContext('2d', { willReadFrequently: true });
  }

  buildStaticWall() {
    const ctx = this.bgCanvas.getContext('2d');
    const w = this.width;
    const h = this.height;
    const grad = ctx.createLinearGradient(0, 0, w, h);
    grad.addColorStop(0, '#e3e8ec');
    grad.addColorStop(1, '#cfd7de');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Subtle soft studio wall backdrop texture
    const img = ctx.getImageData(0, 0, w, h);
    const d = img.data;
    let seed = 73;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let i = 0; i < d.length; i += 4) {
      const n = (rand() - 0.5) * 6;
      d[i] = Math.max(0, Math.min(255, d[i] + n));
      d[i + 1] = Math.max(0, Math.min(255, d[i + 1] + n));
      d[i + 2] = Math.max(0, Math.min(255, d[i + 2] + n));
    }
    ctx.putImageData(img, 0, 0);
  }

  loadPassage(rawPassage) {
    this.wrappedLines = wrapPassageText(rawPassage, 22);
    this.passage = this.wrappedLines.join('\n');
    this.path = this.buildPassageTrajectory(this.wrappedLines);
    this.cursorFloat = 0;
    this.phase = 'writing';
    return this.passage;
  }

  buildPassageTrajectory(lines) {
    const paperLeft = 36;
    const paperRight = 284;
    const totalW = paperRight - paperLeft;
    const paperTopY = 188;

    // Consistent letter sizing across all lines in the passage
    const maxLineUnits = Math.max(
      10,
      ...lines.map((ln) => {
        let u = 0;
        for (const ch of ln) u += ch === ' ' ? 0.9 : 1.0;
        return u;
      })
    );
    const unitW = totalW / maxLineUnits;
    const charW = Math.min(16, unitW * 0.68);
    const charH = Math.min(17, Math.max(12, charW * 1.15));

    const samples = [];
    const pushInterp = (x0, y0, x1, y1, penDown, stepPx = 1.8, liftHeight = 28, wordIdx = 0, flatLift = false) => {
      const dist = Math.hypot(x1 - x0, y1 - y0);
      const n = Math.max(2, Math.ceil(dist / stepPx));
      for (let i = 0; i <= n; i++) {
        const u = i / n;
        const zLift = penDown ? 0 : flatLift ? liftHeight : liftHeight * Math.sin(Math.PI * u);
        samples.push({
          nibX: x0 + (x1 - x0) * u,
          nibY: y0 + (y1 - y0) * u,
          penDown,
          liftHeight: zLift,
          wordIdx,
        });
      }
    };

    let prevX = paperLeft;
    let prevY = paperTopY + charH * 0.5;
    let globalWordIdx = 0;
    const wordCenters = [];

    lines.forEach((lineStr, lineIdx) => {
      // Slight realistic desk row shift (subtle depth shift per line)
      const rowY = paperTopY + (lineIdx % 3) * 3;
      const words = lineStr.split(' ');
      let wxCursor = paperLeft;
      const lineWordIds = [];
      for (const w of words) {
        const wStart = wxCursor;
        const wEnd = wxCursor + Math.max(1, w.length) * unitW;
        wordCenters.push({ x: 0.5 * (wStart + wEnd), y: rowY + charH * 0.5 });
        lineWordIds.push(globalWordIdx++);
        wxCursor = wEnd + unitW * 0.92;
      }

      let cursorX = paperLeft;
      let localWord = 0;

      // Explicit physical carriage return from end of previous line back to left margin!
      if (lineIdx > 0) {
        const nextWid = lineWordIds[0] ?? 0;
        const retLift = charH * 0.45;
        pushInterp(prevX, prevY, paperLeft, rowY + charH * 0.4, false, 4.4, retLift, nextWid, false);
        for (let d = 0; d < 2; d++) {
          samples.push({ nibX: paperLeft, nibY: rowY + charH * 0.4, penDown: false, liftHeight: 0, wordIdx: nextWid });
        }
        prevX = paperLeft;
        prevY = rowY + charH * 0.4;
      }

      for (const ch of lineStr) {
        if (ch === ' ') {
          // Generous word space gap so offline + visual word segmentation is crisp
          cursorX += unitW * 0.92;
          localWord++;
          continue;
        }
        const wid = lineWordIds[Math.min(localWord, lineWordIds.length - 1)] ?? 0;
        const glyph = GLYPHS[ch];
        if (!glyph) {
          cursorX += unitW * 0.6;
          continue;
        }

        const gx = cursorX;
        const gy = rowY;

        glyph.forEach((stroke) => {
          if (stroke.length < 2) return;
          const sx = gx + stroke[0][0] * charW;
          const sy = gy + stroke[0][1] * charH;

          if (samples.length > 0) {
            // Realistic 2-3 mm minimum-jerk lift arc between strokes
            pushInterp(prevX, prevY, sx, sy, false, 3.4, charH * 0.35, wid);
          }
          // Brief touch-down settle
          for (let d = 0; d < 2; d++) {
            samples.push({ nibX: sx, nibY: sy, penDown: true, liftHeight: 0, wordIdx: wid });
          }

          for (let k = 1; k < stroke.length; k++) {
            const ax = gx + stroke[k - 1][0] * charW;
            const ay = gy + stroke[k - 1][1] * charH;
            const bx = gx + stroke[k][0] * charW;
            const by = gy + stroke[k][1] * charH;
            pushInterp(ax, ay, bx, by, true, 1.8, 0, wid);
            prevX = bx;
            prevY = by;
          }
          samples.push({ nibX: prevX, nibY: prevY, penDown: true, liftHeight: 0, wordIdx: wid });
        });

        cursorX += unitW;
      }
    });

    // Lift gently at end of passage
    const lastWid = Math.max(0, wordCenters.length - 1);
    pushInterp(prevX, prevY, prevX, prevY, false, 2, charH * 0.35, lastWid);

    // Smooth planted-wrist anchor across inter-word hand shifts (realistic finger-pivot fulcrum)
    const nS = samples.length;
    for (let i = 0; i < nS; i++) {
      let sx = 0, sy = 0, ws = 0;
      for (let k = -8; k <= 8; k++) {
        const j = Math.max(0, Math.min(nS - 1, i + k));
        const wc = wordCenters[samples[j].wordIdx] || { x: samples[j].nibX, y: paperTopY + charH * 0.5 };
        const w = Math.exp(-(k * k) / 18);
        sx += wc.x * w;
        sy += wc.y * w;
        ws += w;
      }
      samples[i].anchorX = sx / ws;
      samples[i].anchorY = sy / ws;
    }

    return samples;
  }

  renderFrame({ hidePen = false, blindfoldRatio = 0.58 } = {}) {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const blindfoldY = Math.floor(blindfoldRatio * h);

    ctx.drawImage(this.bgCanvas, 0, 0);

    let simState = { writing: false, done: false, progress: 0, penDown: false };

    if (!hidePen && this.path.length > 0) {
      const idx = Math.min(this.path.length - 1, Math.floor(this.cursorFloat));
      const pt = this.path[idx];
      const nextIdx = Math.min(this.path.length - 1, idx + 1);
      const frac = this.cursorFloat - idx;

      const nibX = pt.nibX + (this.path[nextIdx].nibX - pt.nibX) * frac;
      const nibY = pt.nibY + (this.path[nextIdx].nibY - pt.nibY) * frac;
      const liftZ = pt.liftHeight + (this.path[nextIdx].liftHeight - pt.liftHeight) * frac;
      const ax = (pt.anchorX ?? nibX) + ((this.path[nextIdx].anchorX ?? nibX) - (pt.anchorX ?? nibX)) * frac;
      const ay = (pt.anchorY ?? nibY) + ((this.path[nextIdx].anchorY ?? nibY) - (pt.anchorY ?? nibY)) * frac;

      // True 3D rigid-rod finger-pivot kinematics projected through a 45° elevated camera
      const L = this.penLength3D;
      const rx = this.gripRatio;
      const ry = this.gripRatio;
      const lx = 0.14;
      const ly = 0.30;
      const lz = Math.sqrt(1 - lx * lx - ly * ly);
      let vx = lx - (nibX - ax) / (rx * L);
      let vy = ly - (nibY - ay) / (ry * L);
      let vz = lz;
      const vLen = Math.hypot(vx, vy, vz) || 1;
      vx /= vLen;
      vy /= vLen;
      vz /= vLen;

      const paperRefY = 188;
      const sin45 = Math.SQRT1_2;
      const cos45 = Math.SQRT1_2;
      const screenNibX = nibX;
      const screenNibY = paperRefY + (nibY - paperRefY) * sin45 - liftZ * cos45;
      const topX = nibX + L * vx;
      const topY3 = nibY + L * vy;
      const topZ3 = liftZ + L * vz;
      const topY = paperRefY + (topY3 - paperRefY) * sin45 - topZ3 * cos45;
      this.lastPose = { nibX: screenNibX, nibY: screenNibY, topX, topY };

      // Draw ONLY a plain dark pen shaft strictly above the opaque blindfold barrier
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, w, blindfoldY + 2);
      ctx.clip();

      ctx.lineCap = 'round';
      ctx.strokeStyle = '#232931';
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.moveTo(screenNibX, screenNibY);
      ctx.lineTo(topX, topY);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(200, 212, 224, 0.42)';
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(screenNibX - 1.4, screenNibY);
      ctx.lineTo(topX - 1.4, topY);
      ctx.stroke();
      ctx.restore();

      if (this.phase === 'writing') {
        this.cursorFloat += this.speedPtsPerFrame;
        if (this.cursorFloat >= this.path.length - 1) {
          this.cursorFloat = this.path.length - 1;
          this.phase = 'done';
        }
      }

      simState = {
        writing: this.phase === 'writing',
        done: this.phase === 'done',
        progress: this.cursorFloat / Math.max(1, this.path.length - 1),
        penDown: pt.penDown,
      };
    }

    // Opaque barrier hiding the entire desk/paper
    ctx.fillStyle = '#14181e';
    ctx.fillRect(0, blindfoldY, w, h - blindfoldY);

    const img = ctx.getImageData(0, 0, w, h);
    const d = img.data;
    for (let y = 0; y < blindfoldY; y += 2) {
      const row = y * w;
      for (let x = 0; x < w; x += 2) {
        const p = (row + x) * 4;
        const jitter = ((Math.random() - 0.5) * 4) | 0;
        d[p] = Math.max(0, Math.min(255, d[p] + jitter));
        d[p + 1] = Math.max(0, Math.min(255, d[p + 1] + jitter));
        d[p + 2] = Math.max(0, Math.min(255, d[p + 2] + jitter));
      }
    }
    ctx.putImageData(img, 0, 0);

    return { imageData: img, simState };
  }

  /**
   * Render ONLY the tiny requested Native-HD (1280x960) patch strictly above the
   * blindfold horizon so the simulator exercises the exact Stage-2 HD Edge RANSAC pipeline.
   */
  sampleHdPatch({ normX, normY, normW, normH, blindfoldRatio, maxW, maxH }) {
    if (!this.lastPose || this.phase === 'bg-blank') return null;

    const hdW = this.hdW;
    const hdH = this.hdH;
    const blindfoldHdY = Math.floor(blindfoldRatio * hdH);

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

    if (this.hdPatchCanvas.width !== pw) this.hdPatchCanvas.width = pw;
    if (this.hdPatchCanvas.height !== ph) this.hdPatchCanvas.height = ph;

    const ctx = this.hdPatchCtx;
    // Soft studio wall background
    ctx.fillStyle = '#d9e0e6';
    ctx.fillRect(0, 0, pw, ph);

    // Draw crisp high-resolution plain pen barrel inside patch coordinates (strictly above blindfold!)
    const sx = hdW / this.width;
    const sy = hdH / this.height;
    const toPx = (x) => (x * sx - srcX) * (pw / srcW);
    const toPy = (y) => (y * sy - srcY) * (ph / srcH);

    const pTopX = toPx(this.lastPose.topX);
    const pTopY = toPy(this.lastPose.topY);
    const pNibX = toPx(this.lastPose.nibX);
    const pNibY = toPy(this.lastPose.nibY);

    ctx.save();
    ctx.lineCap = 'round';
    ctx.strokeStyle = '#232931';
    ctx.lineWidth = 6 * sx * (pw / srcW);
    ctx.beginPath();
    ctx.moveTo(pNibX, pNibY);
    ctx.lineTo(pTopX, pTopY);
    ctx.stroke();

    // Subtle specular sheen along barrel edge (realistic optical challenge for RANSAC!)
    ctx.strokeStyle = 'rgba(200, 212, 224, 0.40)';
    ctx.lineWidth = 1.3 * sx * (pw / srcW);
    ctx.beginPath();
    ctx.moveTo(pNibX - 1.4 * sx * (pw / srcW), pNibY);
    ctx.lineTo(pTopX - 1.4 * sx * (pw / srcW), pTopY);
    ctx.stroke();
    ctx.restore();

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
}
