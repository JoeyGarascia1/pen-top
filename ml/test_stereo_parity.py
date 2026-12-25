#!/usr/bin/env python3
"""Verify exact Python (ml/features_stereo.py) <-> JS (js/features-stereo.js) 12-ch parity across 100 cases."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ML = Path(__file__).resolve().parent
ROOT = ML.parent
sys.path.insert(0, str(ML))
from features_stereo import extract_stereo_12ch

rng = np.random.default_rng(2026)
cases = []
for i in range(100):
    N = int(rng.integers(18, 320))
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
        # Edge case: flat horizontal line (tiny y span)
        y = np.zeros(N, dtype=np.float64)
    z_thr = float(rng.uniform(0.85, 2.0))
    f = extract_stereo_12ch(np.stack([x, y], 1), z, t, z_valid=zv, z_thresh_mm=z_thr)
    assert f is not None, f"Python returned None on case {i}"
    cases.append(dict(
        x=x.tolist(), y=y.tolist(), z=z.tolist(), zv=zv.tolist(), t=t.tolist(), z_thr=z_thr,
        shape=list(f.shape), flat=f.flatten().tolist(),
    ))

js_code = """
import { extractStereo12ch } from './js/features-stereo.js';
const cases = JSON.parse(await new Promise(r => { let s = ''; process.stdin.on('data', d => s += d); process.stdin.on('end', () => r(s)); }));
let worst = 0;
for (let i = 0; i < cases.length; i++) {
  const c = cases[i];
  const out = extractStereo12ch(
    { x: Float64Array.from(c.x), y: Float64Array.from(c.y), z: Float64Array.from(c.z), zValid: Float64Array.from(c.zv), t: Float64Array.from(c.t) },
    { zThreshMm: c.z_thr }
  );
  if (!out || out.steps !== c.shape[0] || out.inFeatures !== c.shape[1]) {
    console.error('SHAPE MISMATCH case', i, out?.steps, out?.inFeatures, c.shape);
    process.exit(1);
  }
  for (let k = 0; k < out.data.length; k++) {
    const diff = Math.abs(out.data[k] - c.flat[k]);
    if (diff > worst) worst = diff;
  }
}
console.log(`STEREO_12CH_PARITY_OK cases=${cases.length} max_abs_diff=${worst.toExponential(3)}`);
if (worst > 1e-4) process.exit(1);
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
