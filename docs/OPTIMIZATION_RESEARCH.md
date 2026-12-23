# Optimization notes

Working notes from the v3 optimization pass, covering tracking, decoding and browser performance. The figures are development measurements from an Apple M1 MacBook Pro with 8 GB of RAM, and most have not been re-run since. For current accuracy figures, see the [README](../README.md#accuracy).

Phase 1 refers to changes already in the app. Phase 2 refers to ideas for a future v4 model. Line numbers refer to the code as it was then.

---

## 1. Main findings

| Priority | Category | Verified Root Cause | Quantified Impact | Action |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **Sim-to-Real Physics** | `ml/pentop_physics_v3.py:229` projected nibs with unobservable 3D-foreshortened `(meas_dx, meas_dy)`, while live JS (`direct-hd-tracker.js:504`) only observes 2D unit vectors `(unit_sh_x, unit_sh_y)`. | Real 2D unit `L=1.0x`: **84.5% CER** vs Raw `L=0`: **28.1% CER** on deployed v3 ONNX. | **Phase 1 (Implemented):** Add `L=0` to the Auto-Lever sweep. **Phase 2 (v4):** Train with true 2D unit vectors + `L=0` mix. |
| **P0** | **ONNX WASM Speed & Parity** | Dynamic per-tensor `QUInt8` (`ml/export_onnx.py:74`) helps ARM64 native CPU (1.9×) but **hurts Browser WASM SIMD by 2.0×** (`54.1 ms` vs `28.0 ms` FP32), slows init **10×** (`276 ms` vs `27 ms`), and adds `maxDiff=22.4` on real ink (`+0.55% CER / +1.8% WER`). | **2.0× faster browser inference**, **10× faster init**, **`99.99%` parity** (`maxDiff=0.20`), `7.2 MB` file size via FP16 weight storage. | **Phase 1 (Implemented):** Switch ONNX export to FP16-weight storage (constant-folded to FP32 WASM SIMD at load). |
| **P0** | **Beam Search + `B=1` Padding Bug** | Unmasked `SqueezeExcite1D` + `BatchNorm1d` trained on `B=48` padded to `T=288` shifted `B=1` unpadded inference; beam search had no partial-word prefix lookahead and a double-space bug. | **EverydayEng WER `41.8% → 38.3%`** (`-3.5%` to `-5.2%`), **UnseenBRUSH `-2.3%` WER**, **short-phrase LeverCliff `-29.3%` WER** — zero retraining. | **Phase 1 (Implemented):** Pad `B=1` to `T=288` in Worker + Prefix-Trie Lookahead + `T=1.15` + `beamWidth=24` + double-space guard. |
| **P0** | **60 FPS & 400 MB RAM Hygiene** | Locked HD mode still ran dead `procCtx.getImageData` (20 MB/s GC) + `putImageData` + 120×/s `hdPatchCanvas` resizes; paused clips spun at 60 fps; `renderPassageToCanvas` fired ~1,800 `ctx.stroke()` calls/redraw; eager Worker burned ~400 MB idle RAM; missing COOP/COEP blocked multi-threaded WASM & ETag caching. | **~80% less GPU↔CPU traffic**, **0% paused CPU**, **10–30× faster sheet draw**, **~400 MB idle RAM saved**, **0-byte reloads**, **2–4T WASM**. | **Phase 1 (Implemented):** All fixed across `app.js`, `kinematics.js`, `neural-worker.js`, `server.mjs`. |
| **P1** | **Tracker & Calibration Bugs** | Hardcoded `+20.6°` prior locked out left-handed pens' `angleValid`; `shaftMaxW=140` downscaled tilted pens; coarse `step=2` ZNCC skipped `(0,0)`; `ux/uy` ignored `CalibrationSolver.invA` (`+7.0%` CER) & `invertY`; `leverLengthPx` wasn't synced after 4-step calibration. | Unblocks left-handed & steep-tilt users, eliminates `+7.0%` calibrated sign-flip penalty and downward barrel-slide drift. | **Phase 1 (Implemented):** All fixed in `direct-hd-tracker.js`, `kinematics.js`, `app.js`. |

---

## 2. Browser inference speed (Apple M1)

| Runtime & Precision | File Size | Session Init | `B=1, T=160` | `B=1, T=240` | `B=1, T=288` | Real `maxDiff` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Native CPU ORT (1T) INT8 | 3.64 MB | ~25 ms | 4.58 ms | ~6.0 ms | 7.31 ms | 22.35 |
| Native CPU ORT (1T) FP32 | 14.39 MB | ~15 ms | 8.14 ms | ~11.8 ms | 14.29 ms | 0.000 |
| Browser WASM SIMD (1T) **Dynamic INT8** *(old)* | 3.64 MB | 276.5 ms | 33.6–41.9 ms | 44.8–54.1 ms | 54.12 ms | 22.35 |
| Browser WASM SIMD (1T) **FP32 / FP16-Storage** | 7.19 MB (FP16-wt) | ~27–60 ms | **16.3–18.9 ms** | **24.8–28.8 ms** | **28.05 ms** | **0.200** |

> **Why FP16-Weight Storage beats Dynamic INT8 in the browser:** WASM SIMD 1.0 lacks ARM64 `SDOT` instructions and runs 76 runtime float→u8 quantization scans per forward pass. Storing weights as `FLOAT16` with `Cast(to=FLOAT)` lets ONNX Runtime constant-fold once during session creation, running 100% native FP32 WASM SIMD at half the file size and `99.99%` argmax fidelity.

---

## 3. Ideas for v4

None of these are implemented yet. Training v4 is expected to take about two hours on an M1.

1. **True Monocular 2D Unit Shaft Physics (`ml/pentop_physics_v3.py`):**
   - Replace oracle 3D `(meas_dx, meas_dy)` projection with observable 2D unit `(unit_sh_x, unit_sh_y)` and train 50% at raw `L=0` + 50% across `L_2d ∈ [0.1, 1.25]`.
   - Filter out physically unreachable poses (`cam_dy <= 0`, `|angle| > 65°` — currently 25–33% of v3 samples!) and add pinhole `1/Z` perspective + rolling-shutter skew + lift-coupled pitch.
2. **14-Channel Shaft-Velocity & Polarity Features + Resolution Upgrade:**
   - Add `d_shx`, `d_shy`, and line-level polarity `corr(dx, d_shx)` (explicitly signaling upright `+1` vs. finger-inverted `-1` strokes, unlocking `<12%` CER even at `L=0.4x` and `L=0.0x`).
   - Tighten `step_ratio: 0.19 → 0.14` and `max_steps: 288 → 448` to stop narrow-letter deletions (`i`, `l`, `r` currently get only 1.8–2.3 CTC frames at `p10`).
3. **Mask-Aware Architecture (`ml/model.py`):**
   - Replace `BatchNorm1d` with `GroupNorm(16, ch)` and pass explicit sequence length masks into `SqueezeExcite1D` + every dilated `MultiScaleConvBlock` (permanently eliminating `B=1` vs `B=48` padding drift and cross-lever BN shift).
4. **Clean Synthetic Character Stitching (`ml/prepare_v2_data.py`, `ml/train_v2.py`):**
   - Separate lowercase and uppercase character buckets (fixing 3× height jumps from mid-word capitals), scale kerning/word spacing proportionally to each writer's true median `H_px` (`~30 px`, not hardcoded `65 px`), and build EverydayEng validation from real grammatical spans instead of random word bags.
5. **Continuous-Time RTS Kalman Smoother & Macro Barrel-Width Z-Scale (`js/kinematics.js`, `js/direct-hd-tracker.js`):**
   - Replace sample-index Gaussian smoothing with a 3-state `[p, v, a]` RTS Kalman smoother using exact `dt` and confidence-weighted noise `R` (with predict-only across `!angleValid` for $C^2$-smooth `dTheta`).
   - Use perpendicular barrel width `w_perp = (medW / scaleX) * uy` (heavily smoothed) to compensate 1.3–1.4× macro perspective keystoning between top and bottom lines of a notebook, and de-skew rolling-shutter barrel tilt (`~1.0°` on fast horizontal strokes).
