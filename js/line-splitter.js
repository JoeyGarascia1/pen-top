/**
 * Splits a whole recording into written lines after the fact, from the pen top only.
 * A new line starts where the hand sweeps back across a large part of the current line in one quick move.
 * The sweep itself belongs to no line. It needs no pen-down guess, so it also works with penUpMode "continuous".
 *
 * samples: [{ tx, ty, t }] in capture order (tx, ty in frame widths, t in ms); mirrorX as in kinematics.js.
 * Returns [[start, end), ...] index ranges.
 */
export function splitWrittenLines(samples, { mirrorX = true, minSweep = 0.045, ratio = 0.45, maxSweepMs = 1600, minSamples = 12 } = {}) {
  const n = samples.length;
  if (n < 2 * minSamples) return [[0, n]];
  const x = samples.map((s) => (mirrorX ? -s.tx : s.tx));
  const xs = x.map((_, i) => { // 5-point mean, to ignore small steps forward inside a sweep
    let a = 0, c = 0;
    for (let k = Math.max(0, i - 2); k <= Math.min(n - 1, i + 2); k++) { a += x[k]; c++; }
    return a / c;
  });
  const out = [];
  let start = 0, lo = xs[0], hi = xs[0], i = 1;
  while (i < n) {
    if (xs[i] < xs[i - 1]) { // follow the backward run
      let j = i;
      while (j < n && xs[j] < xs[j - 1]) j++;
      const back = xs[i - 1] - xs[j - 1], ms = samples[j - 1].t - samples[i - 1].t;
      if (i - 1 - start >= minSamples && back >= Math.max(minSweep, ratio * (hi - lo)) && ms <= maxSweepMs) {
        out.push([start, i]);
        start = j - 1; lo = hi = xs[start]; i = j;
        continue;
      }
      for (let k = i; k < j; k++) lo = Math.min(lo, xs[k]);
      i = j;
    } else { hi = Math.max(hi, xs[i]); i++; }
  }
  if (n - start < minSamples && out.length) out[out.length - 1][1] = n;
  else out.push([start, n]);
  return out;
}
