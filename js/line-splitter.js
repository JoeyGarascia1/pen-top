/**
 * Splits a whole recording into written lines after the fact, from the pen top only.
 * A new line starts where the hand sweeps back across a large part of the current line in one quick move.
 * Guards against planted-wrist finger-pivot writing where the pen top moves backward slightly during each word.
 * The sweep itself belongs to no line. It needs no pen-down guess, so it also works with penUpMode "continuous" or "hmm".
 *
 * samples: [{ tx, ty, t }] in capture order (tx, ty in frame widths, t in ms); mirrorX as in kinematics.js.
 * Returns [[start, end), ...] index ranges.
 */
export function splitWrittenLines(
  samples,
  { mirrorX = true, minSweep = 0.11, ratio = 0.45, maxSweepMs = 1800, minSamples = 20 } = {}
) {
  const n = samples.length;
  if (n < 2 * minSamples) return [[0, n]];
  const x = samples.map((s) => {
    const v = s ? (mirrorX ? -s.tx : s.tx) : NaN;
    return Number.isFinite(v) ? v : NaN;
  });
  // 5-point moving average ignores single-frame jitter (and non-finite gaps) inside a return sweep
  const xs = new Float64Array(n);
  let firstFinite = NaN;
  for (let i = 0; i < n; i++) {
    let a = 0, c = 0;
    for (let k = Math.max(0, i - 2); k <= Math.min(n - 1, i + 2); k++) {
      if (Number.isFinite(x[k])) {
        a += x[k];
        c++;
      }
    }
    if (c > 0) {
      xs[i] = a / c;
      if (!Number.isFinite(firstFinite)) firstFinite = xs[i];
    } else {
      xs[i] = NaN;
    }
  }
  if (!Number.isFinite(firstFinite)) return [[0, n]];
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(xs[i])) xs[i] = i > 0 ? xs[i - 1] : firstFinite;
  }

  // Global horizontal span across the recording prevents small single-word planted-wrist swings
  // at the start of a line from being mistaken for a full carriage return.
  let gLo = Infinity, gHi = -Infinity;
  for (let i = 0; i < n; i++) {
    if (xs[i] < gLo) gLo = xs[i];
    if (xs[i] > gHi) gHi = xs[i];
  }
  const globalSpan = gHi - gLo;
  const minLineSweep = Math.max(minSweep, 0.25 * globalSpan);

  const minSegSpan = 0.35 * minLineSweep;
  const hasGenuineWriting = (segStart, segEnd) => {
    if (segEnd - segStart < minSamples) return false;
    let sLo = Infinity, sHi = -Infinity, downFrames = 0;
    for (let k = segStart; k < segEnd; k++) {
      const v = xs[k];
      if (v < sLo) sLo = v;
      if (v > sHi) sHi = v;
      const samp = samples[k];
      if (samp && !samp.gap && samp.rawPenDown !== false) downFrames++;
    }
    return sHi - sLo >= minSegSpan && downFrames >= 8;
  };

  const out = [];
  let start = 0, lo = xs[0], hi = xs[0], i = 1;
  while (i < n) {
    if (xs[i] < xs[i - 1]) {
      let j = i;
      while (j < n && xs[j] <= xs[j - 1]) j++;
      let end = j;
      while (end > i && xs[end - 1] === xs[end - 2]) end--;
      const back = xs[i - 1] - xs[end - 1];
      const ms = samples[end - 1].t - samples[i - 1].t;
      const lineSpan = hi - lo;
      if (
        i - 1 - start >= minSamples &&
        lineSpan >= minLineSweep &&
        back >= Math.max(minLineSweep, ratio * lineSpan) &&
        ms <= maxSweepMs
      ) {
        // Trim ONLY the fast carriage-return core so slow planted-wrist leftward pen-top motion
        // on the last word of a line (e.g. "TOP") is preserved instead of cut off!
        let maxSpd = 0;
        for (let k = i; k < end; k++) {
          const dt = Math.max(1, samples[k].t - samples[k - 1].t);
          const spd = (xs[k - 1] - xs[k]) / dt;
          if (spd > maxSpd) maxSpd = spd;
        }
        const fastThr = maxSpd * 0.28;
        let sweepStart = i;
        while (sweepStart < end - 1) {
          const dt = Math.max(1, samples[sweepStart].t - samples[sweepStart - 1].t);
          if ((xs[sweepStart - 1] - xs[sweepStart]) / dt >= fastThr) break;
          sweepStart++;
        }
        let sweepEnd = end - 1;
        while (sweepEnd > sweepStart) {
          const dt = Math.max(1, samples[sweepEnd].t - samples[sweepEnd - 1].t);
          if ((xs[sweepEnd - 1] - xs[sweepEnd]) / dt >= fastThr) break;
          sweepEnd--;
        }
        const segEnd = Math.max(start + minSamples, sweepStart);
        const nextStart = Math.min(n, sweepEnd + 1);
        const prevHasWriting = hasGenuineWriting(start, segEnd);
        const tailHasWriting = hasGenuineWriting(nextStart, n);
        if (prevHasWriting && tailHasWriting) {
          out.push([start, segEnd]);
          start = nextStart;
          if (start >= n) break;
          lo = hi = xs[start];
          const nextI = Math.max(end, start + 1);
          for (let k = start + 1; k < nextI && k < n; k++) {
            if (xs[k] < lo) lo = xs[k];
            if (xs[k] > hi) hi = xs[k];
          }
          i = nextI;
          continue;
        } else if (prevHasWriting && !tailHasWriting) {
          // Trailing return sweep back to left margin followed only by hover — trim sweep without emitting phantom line 2
          out.push([start, segEnd]);
          start = n;
          break;
        }
      }
      for (let k = i; k < j; k++) {
        if (xs[k] < lo) lo = xs[k];
      }
      i = j;
    } else {
      if (xs[i] > hi) hi = xs[i];
      i++;
    }
  }
  if ((start < n && hasGenuineWriting(start, n)) || (out.length === 0 && start < n)) {
    out.push([start, n]);
  }
  return out;
}
