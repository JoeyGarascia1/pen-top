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
  const x = samples.map((s) => (mirrorX ? -s.tx : s.tx));
  // 5-point moving average ignores single-frame jitter inside a return sweep
  const xs = x.map((_, i) => {
    let a = 0, c = 0;
    for (let k = Math.max(0, i - 2); k <= Math.min(n - 1, i + 2); k++) {
      a += x[k];
      c++;
    }
    return a / c;
  });

  // Global horizontal span across the recording prevents small single-word planted-wrist swings
  // at the start of a line from being mistaken for a full carriage return.
  let gLo = Infinity, gHi = -Infinity;
  for (let i = 0; i < n; i++) {
    if (xs[i] < gLo) gLo = xs[i];
    if (xs[i] > gHi) gHi = xs[i];
  }
  const globalSpan = gHi - gLo;
  const minLineSweep = Math.max(minSweep, 0.42 * globalSpan);

  const out = [];
  let start = 0, lo = xs[0], hi = xs[0], i = 1;
  while (i < n) {
    if (xs[i] < xs[i - 1]) {
      let j = i;
      while (j < n && xs[j] < xs[j - 1]) j++;
      const back = xs[i - 1] - xs[j - 1];
      const ms = samples[j - 1].t - samples[i - 1].t;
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
        for (let k = i; k < j; k++) {
          const dt = Math.max(1, samples[k].t - samples[k - 1].t);
          const spd = (xs[k - 1] - xs[k]) / dt;
          if (spd > maxSpd) maxSpd = spd;
        }
        const fastThr = maxSpd * 0.28;
        let sweepStart = i;
        while (sweepStart < j - 1) {
          const dt = Math.max(1, samples[sweepStart].t - samples[sweepStart - 1].t);
          if ((xs[sweepStart - 1] - xs[sweepStart]) / dt >= fastThr) break;
          sweepStart++;
        }
        let sweepEnd = j - 1;
        while (sweepEnd > sweepStart) {
          const dt = Math.max(1, samples[sweepEnd].t - samples[sweepEnd - 1].t);
          if ((xs[sweepEnd - 1] - xs[sweepEnd]) / dt >= fastThr) break;
          sweepEnd--;
        }
        out.push([start, Math.max(start + minSamples, sweepStart)]);
        start = Math.min(n - 1, sweepEnd + 1);
        lo = hi = xs[start];
        i = Math.max(j, start + 1);
        continue;
      }
      for (let k = i; k < j; k++) lo = Math.min(lo, xs[k]);
      i = j;
    } else {
      hi = Math.max(hi, xs[i]);
      i++;
    }
  }
  if (n - start < minSamples && out.length) out[out.length - 1][1] = n;
  else out.push([start, n]);
  return out;
}
