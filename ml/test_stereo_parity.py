#!/usr/bin/env python3
"""Verify exact Python (ml/features_stereo.py) <-> JS (js/features-stereo.js) 12-ch AND 18-ch parity across 100 cases."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ML = Path(__file__).resolve().parent
ROOT = ML.parent
sys.path.insert(0, str(ML))
from features_stereo import extract_stereo_12ch, extract_stereo_18ch

rng = np.random.default_rng(2026)
cases = []
for i in range(100):
    N = int(rng.integers(18, 360))
    t = np.cumsum(rng.uniform(0.012, 0.036, N))
    t -= t[0]
    x = np.linspace(0.0, float(rng.uniform(25.0, 140.0)), N) + rng.normal(0, 1.5, N)
    y = float(rng.uniform(3.0, 14.0)) * np.sin(t * float(rng.uniform(4.0, 18.0))) + rng.normal(0, 0.8, N)
    z = np.maximum(0.0, float(rng.uniform(0.0, 3.5)) * np.sin(t * 6.0)) + rng.normal(0, 0.25, N)
    zv = np.ones(N, dtype=np.float64)
    if i % 3 == 0 and N > 24:
        s0 = int(rng.integers(2, N - 12))
        zv[s0 : s0 + 8] = 0.0
        z[s0 : s0 + 8] = 0.0
    if i == 0:
        y = np.zeros(N, dtype=np.float64)
    # 3D barrel direction in paper frame (smoothly oscillating unit vector) + miss_mm
    dp = np.stack([
        0.18 + 0.09 * np.sin(t * 5.0) + rng.normal(0, 0.01, N),
        0.48 + 0.09 * np.cos(t * 4.2) + rng.normal(0, 0.01, N),
        -0.85 + 0.04 * np.sin(t * 3.1) + rng.normal(0, 0.01, N),
    ], axis=1)
    dp /= np.linalg.norm(dp, axis=1, keepdims=True)
    miss = np.clip(np.abs(rng.normal(0.55, 0.45, N)), 0.0, 12.0)
    z_thr = float(rng.uniform(0.85, 2.0))

    f12 = extract_stereo_12ch(np.stack([x, y], 1), z, t, z_valid=zv, z_thresh_mm=z_thr)
    f18 = extract_stereo_18ch(np.stack([x, y], 1), z, t, d_page=dp, miss_mm=miss, z_valid=zv, z_thresh_mm=z_thr)
    assert f12 is not None and f18 is not None, f"Python returned None on case {i}"
    cases.append(dict(
        x=x.tolist(), y=y.tolist(), z=z.tolist(), zv=zv.tolist(), t=t.tolist(),
        dxp=dp[:, 0].tolist(), dyp=dp[:, 1].tolist(), dzp=dp[:, 2].tolist(), miss=miss.tolist(),
        z_thr=z_thr,
        shape12=list(f12.shape), flat12=f12.flatten().tolist(),
        shape18=list(f18.shape), flat18=f18.flatten().tolist(),
    ))

js_code = """
import { extractStereo12ch, extractStereo18ch } from './js/features-stereo.js';
const cases = JSON.parse(await new Promise(r => { let s = ''; process.stdin.on('data', d => s += d); process.stdin.on('end', () => r(s)); }));
let worst12 = 0, worst18 = 0;
for (let i = 0; i < cases.length; i++) {
  const c = cases[i];
  const o12 = extractStereo12ch(
    { x: Float64Array.from(c.x), y: Float64Array.from(c.y), z: Float64Array.from(c.z), zValid: Float64Array.from(c.zv), t: Float64Array.from(c.t) },
    { zThreshMm: c.z_thr }
  );
  if (!o12 || o12.steps !== c.shape12[0] || o12.inFeatures !== c.shape12[1]) {
    console.error('12CH SHAPE MISMATCH case', i); process.exit(1);
  }
  for (let k = 0; k < o12.data.length; k++) worst12 = Math.max(worst12, Math.abs(o12.data[k] - c.flat12[k]));

  const o18 = extractStereo18ch(
    {
      x: Float64Array.from(c.x), y: Float64Array.from(c.y), z: Float64Array.from(c.z), zValid: Float64Array.from(c.zv), t: Float64Array.from(c.t),
      dxPage: Float64Array.from(c.dxp), dyPage: Float64Array.from(c.dyp), dzPage: Float64Array.from(c.dzp), missMm: Float64Array.from(c.miss),
    },
    { zThreshMm: c.z_thr }
  );
  if (!o18 || o18.steps !== c.shape18[0] || o18.inFeatures !== c.shape18[1]) {
    console.error('18CH SHAPE MISMATCH case', i); process.exit(1);
  }
  for (let k = 0; k < o18.data.length; k++) worst18 = Math.max(worst18, Math.abs(o18.data[k] - c.flat18[k]));
}
console.log(`STEREO_PARITY_OK cases=${cases.length} 12ch_max_diff=${worst12.toExponential(3)} 18ch_max_diff=${worst18.toExponential(3)}`);
if (worst12 > 1e-4 || worst18 > 1e-4) process.exit(1);
"""

res = subprocess.run(
    ["node", "--input-type=module", "-e", js_code],
    cwd=str(ROOT),
    input=json.dumps(cases),
    text=True,
    capture_output=True,
    check=True,
)
print(res.stdout.strip())
