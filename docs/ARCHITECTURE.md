# Architecture

PenTop reconstructs handwriting from the motion of a plain pen's cap and upper barrel without ever inspecting the paper below the blindfold horizon.

```mermaid
flowchart LR
    Cam1["Cam 1 · Webcam / Clip"] --> Track1["PenPoseTracker<br/>96px barrel patch · 0 paper px"]
    Cam2["Cam 2 · iPhone USB-C (Optional 3D)"] --> Track2["PenPoseTracker<br/>60 fps · 0 paper px"]
    Track1 -->|"raw cap (x,y), barrel θ, captureTime"| Stereo["Stereo 3D Engine (Optional)<br/>9-DOF RS de-skew · 11-state IEKF+RTS"]
    Track2 --> Stereo
    Track1 -->|"single-cam path"| Kin["Kinematics<br/>line-splitter, adaptive 3D rebuild, sheet"]
    Stereo -->|"metric nib (x,y,z) + dPage + miss"| Kin
    Kin -->|"zero-copy Float32Array"| Worker["Web Worker (MT-WASM)<br/>4.94M v4r / 6.14M v6-Stereo ONNX"]
    Worker --> Local["Local Transcript"]
    Kin -->|"rendered passage PNG"| Server["Local Server (127.0.0.1)<br/>sandboxed agy CLI"]
    Server --> Gemini["Gemini 4 Neon Transcript"]
```

## The optical exclusion horizon

The user drags a red horizontal exclusion line across the camera feed (and independently across Camera 2 in Dual-Camera Stereo 3D mode) so the entire notebook sits below it.

- **Main tracker** ([pen-pose-tracker.js](../js/pen-pose-tracker.js)): crops each native-HD frame strictly above the blindfold line before any pixels are read (`0` paper pixels inspected).
- **Fallback tracker** ([vision-engine.js](../js/vision-engine.js)): stops every background-subtraction and edge loop strictly above the horizon line.

The horizon restricts tracking and live visual display (replaced with a diagonal-hatched Optical Exclusion Zone); raw saved clips contain the full camera frame and remain local and git-ignored.

## Tracking

- **End-anchored whole-barrel pose alignment (`PenPoseTracker`):** Click-to-lock runs a local Radon edge search around the cap to measure barrel angle, width, and cap end landmark, then tracks a rectified ~96 px barrel patch with coarse NCC + robust Tukey-weighted Gauss-Newton on `(x, y, θ)` simultaneously, plus end-anchoring to suppress longitudinal sliding on smooth pens. Resolution scaling (`hdW / 1280`) keeps `720p` and `1080p` cameras identical.
- **Anti-drift & tracking-slip guards:** Anchor-template correlation, patch contrast checks, calibration disagreement rejection, and a live red "tracking is off" banner (which also marks slipped takes `offTrack` so `ml/check_sample.py` and `ml/finetune_personal.py` flag/skip them).
- **Capture-accurate timing & optional sound:** Uses `requestVideoFrameCallback` (`captureTime` / `presentationTime`) for both cameras, records per-take clips & calibration step films (`beginTake`/`keepCalibStep`), and optionally records raw built-in microphone audio as a separate file alongside video takes.

## Single-Camera Reconstruction vs. Dual-Camera Stereo 3D

[kinematics.js](../js/kinematics.js) turns raw tracked poses into multi-line passages:

- **Single-camera mode:**
  1. **Raw neural path (`forNeural: true`):** Passes unsmoothed, lever-0 raw pen-top coordinates and unit 2D barrel direction directly to the 19-channel `PenTop v4` neural decoder.
  2. **Adaptive visual sheet rebuild:** When planted-wrist finger-pivoting is detected (`corr < -0.35`, where the pen top moves opposite the nib), automatically rebuilds upright nib coordinates for the Passage Sheet and optional Gemini 4 Neon image.
  3. **Post-recording line splitting ([line-splitter.js](../js/line-splitter.js)):** Splits multi-line passages from fast right-to-left carriage-return sweeps while guarding against backward planted-wrist word swings.
- **Dual-camera Stereo 3D mode ([stereo-engine.js](../js/stereo-engine.js)):**
  1. **16-second zero-checkerboard calibration (10 s wave):** Solves asynchronous USB/ISP lag `Δt₀`, extrinsics `(R, t)`, click-height offset `Δu₂`, and rolling-shutter readout `(tRead1, tRead2)` via 9-DOF Levenberg–Marquardt BA, closed-form nib-pinned pen length `L_u`, and SVD 3D paper plane `(p₀, eₓ, eᵧ, nₚ, z_thresh)`.
  2. **11-State 3D Rigid-Rod IEKF + Offline RTS Smoother + Rolling-Shutter De-Skew:** Compensates per-row cap timestamps and intra-frame barrel tilt shear (`1.84 → 0.70 mm` XY under 18/8 ms RS), then fuses both asynchronous streams in metric paper coordinates (`x = [N, vN, tx, ty, vtx, vty, bz]`) with Student-t innovation weighting and online paper Z-drift tracking (`0.63 mm` XY / `0.21 mm` Z RMS, `99.0%` 2 mm pen-up F1).
  3. **Epipolar 1D Re-Lock & Fault Tolerance:** Uses the calibrated Fundamental matrix `F` to re-acquire a lost pen cap along a 1D depth ray in `<1 ms` (`0.34 px` on a `380 px` teleport), gates template updates on `missMm < 2.5 mm`, bridges 1-camera occlusions with backward RTS smoothing (`0.64 mm` RMS), and runs an independent 15-frame raw `d_miss` bump watchdog.

## Decoding

### Local neural readers (`PenTop v4r` & `PenTop v6-Stereo`)

[neural-worker.js](../js/neural-worker.js) runs entirely off the UI thread in an ES-module Web Worker using ONNX Runtime Web (`2–4` WASM SIMD threads when COOP/COEP cross-origin isolated), automatically swapping between single-camera and stereo models while calling `session.release()` first so browser RAM never doubles:

1. **Single-camera (`PenTop v4r`):** [features-v4.js](../js/features-v4.js) extracts **19 live-geometry features** (exact mirror of [ml/features_v4.py](../ml/features_v4.py), max diff `1.2e-13`) for `models/pentop-ctc.onnx` (**4.94M parameters**, `9.47 MB` FP16, `12-Conv SE + 2-Attention`, `maxSteps = 448`, retrained on realistic hand motion).
2. **Dual-camera Stereo 3D (`PenTop v6-Stereo`):** [features-stereo.js](../js/features-stereo.js) extracts **18 metric nib + 3D barrel + quality features** (exact mirror of [ml/features_stereo.py](../ml/features_stereo.py), max diff `1.5e-14`) for `models/pentop-v4-stereo.onnx` (**6.14M parameters**, `12.14 MB` FP16, `12-Conv SE + SC-CTC(4,8) + 3-RoPE-Attention + SwiGLU + LayerNorm`, `maxSteps = 640`, retrained on realistic hand motion).
3. Both models are decoded by a unified CTC prefix beam search fusing a scrubbed **35,072-word lexicon** (`models/lexicon-50k.json`) with a **5-gram character backoff LM** (`models/charlm.json`) and frame-entropy confidence-gated LM scaling, verified bit-identical to [ml/beam_search.py](../ml/beam_search.py) (`max score diff 1.4e-14`).

If ONNX cannot load, [recognizer.js](../js/recognizer.js) falls back to template matching.

### Optional Gemini 4 Neon reader

When enabled and the local `agy` CLI is installed, the rendered Passage Sheet PNG is posted to the local server, which invokes `agy` in read-only `--mode plan --sandbox` mode and validates strict JSON schema output.

## Server security

[server.mjs](../server.mjs) is strictly local-only:

- Binds `127.0.0.1` only and validates the `Host` header (blocks DNS rebinding).
- All `/api/*` endpoints require same-origin `Origin` and custom `X-PenTop-Client: 1` headers (blocks cross-site POSTs and refuses cross-origin `OPTIONS` preflights).
- Runs `agy` in read-only `--mode plan --sandbox` with a hard 90-second kill timeout.
- Serves static assets from a strict allowlist (`index.html`, `styles.css`, `js/`, `models/`, `vendor/ort/`, `vendor/fonts/`, `clips/`). Never serves `server.mjs`, `captures/`, `.claude/`, or `ml/`.
