# Architecture

PenTop reconstructs handwriting from the motion of a plain pen's cap and upper barrel without ever inspecting the paper below the blindfold horizon.

```mermaid
flowchart LR
    Cam1["Cam 1 · Webcam / Clip"] --> Track1["PenPoseTracker<br/>96px barrel patch · 0 paper px"]
    Cam2["Cam 2 · iPhone USB-C (Optional 3D)"] --> Track2["PenPoseTracker<br/>60 fps · 0 paper px"]
    Track1 -->|"raw cap (x,y), barrel θ, captureTime"| Stereo["Stereo 3D Engine (Optional)<br/>Catmull-Rom sync · cap-ray + barrel-plane"]
    Track2 --> Stereo
    Track1 -->|"single-cam path"| Kin["Kinematics<br/>line-splitter, adaptive 3D rebuild, sheet"]
    Stereo -->|"metric nib (x, y, z mm)"| Kin
    Kin -->|"zero-copy Float32Array"| Worker["Web Worker (MT-WASM)<br/>4.94M PenTop v4 ONNX + 5-gram beam"]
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

- **Whole-barrel pose alignment (`PenPoseTracker`):** Click-to-lock runs a local Radon edge search around the cap to measure barrel angle and width, then tracks a rectified ~96 px barrel patch with coarse NCC + robust Tukey-weighted Gauss-Newton on `(x, y, θ)` simultaneously. Resolution scaling (`hdW / 1280`) keeps `720p` and `1080p` cameras identical.
- **Anti-drift guards:** Anchor-template correlation and patch contrast checks prevent background sticking if the pen leaves the frame.
- **Capture-accurate timing:** Uses `requestVideoFrameCallback` (`captureTime` / `presentationTime`) so display refresh jitter never corrupts velocities or dual-camera sync.

## Single-Camera Reconstruction vs. Dual-Camera Stereo 3D

[kinematics.js](../js/kinematics.js) turns raw tracked poses into multi-line passages:

- **Single-camera mode:**
  1. **Raw neural path (`forNeural: true`):** Passes unsmoothed, lever-0 raw pen-top coordinates and unit 2D barrel direction directly to the 19-channel `PenTop v4` neural decoder.
  2. **Adaptive visual sheet rebuild:** When planted-wrist finger-pivoting is detected (`corr < -0.35`, where the pen top moves opposite the nib), automatically rebuilds upright nib coordinates for the Passage Sheet and optional Gemini 4 Neon image.
  3. **Post-recording line splitting ([line-splitter.js](../js/line-splitter.js)):** Splits multi-line passages from fast right-to-left carriage-return sweeps while guarding against backward planted-wrist word swings.
- **Dual-camera Stereo 3D mode ([stereo-engine.js](../js/stereo-engine.js)):**
  1. **12-second zero-checkerboard calibration:** Solves asynchronous USB/ISP lag `Δt₀`, extrinsics `(R, t)`, click-height offset `Δu₂` via 7-DOF Levenberg–Marquardt BA, closed-form nib-pinned pen length `L_u`, and SVD 3D paper plane `(p₀, eₓ, eᵧ, nₚ, z_thresh)`.
  2. **Metric 3D nib reconstruction:** Resamples Cam 1 (`30 fps`) onto Cam 2 (`60 fps`) with 4-point non-uniform Catmull-Rom cubic interpolation, triangulates 3D cap `T` by ray midpoint, intersects the two 3D barrel planes `n₁ × n₂` for exact 3D rod direction `d` (zero aperture error), and projects `N = T + L_u d` onto the metric paper plane `(x_mm, y_mm, z_mm)` with `~0.86 mm` XY / `~0.35 mm` Z RMS and `98%` 2 mm pen-up F1.
  3. **Fault tolerance:** Brief 1-camera occlusions use a closed-form rigid-rod circle-plane fallback with two-sided Hermite depth bridging; a 15-frame `d_miss` watchdog alerts if a camera is bumped or Center Stage turns on.

## Decoding

### Local neural readers (`PenTop v4` & `PenTop v4-Stereo`)

[neural-worker.js](../js/neural-worker.js) runs entirely off the UI thread in an ES-module Web Worker using ONNX Runtime Web (`2–4` WASM SIMD threads when COOP/COEP cross-origin isolated), automatically swapping between single-camera and stereo models while calling `session.release()` first so browser RAM never doubles:

1. **Single-camera (`PenTop v4`):** [features-v4.js](../js/features-v4.js) extracts **19 live-geometry features** (exact mirror of [ml/features_v4.py](../ml/features_v4.py), max diff `1.2e-13`) for `models/pentop-ctc.onnx` (**4.94M parameters**, `9.47 MB` FP16, `4.6–11.3 ms` per line in 4-thread CPU ORT).
2. **Dual-camera Stereo 3D (`PenTop v4-Stereo`):** [features-stereo.js](../js/features-stereo.js) extracts **12 metric nib + height features** (exact mirror of [ml/features_stereo.py](../ml/features_stereo.py), max diff `2.45e-14`) for `models/pentop-v4-stereo.onnx` (**4.94M parameters**, `9.46 MB` FP16, `6.1–13.6 ms` per line in 4-thread CPU ORT).
3. Both models use `12` masked depthwise-separable Conv+SE blocks + `2` multi-head self-attention layers (`maxSteps = 448`, `padSteps = 0`), decoded by a unified CTC prefix beam search fusing a **46,693-word lexicon** (`models/lexicon-50k.json`) with a **5-gram character backoff LM** (`models/charlm.json`), verified bit-identical to [ml/beam_search.py](../ml/beam_search.py).

If ONNX cannot load, [recognizer.js](../js/recognizer.js) falls back to template matching.

### Optional Gemini 4 Neon reader

When enabled and the local `agy` CLI is installed, the rendered Passage Sheet PNG is posted to the local server, which invokes `agy` in read-only `--mode plan --sandbox` mode and validates strict JSON schema output.

## Server security

[server.mjs](../server.mjs) is strictly local-only:

- Binds `127.0.0.1` only and validates the `Host` header (blocks DNS rebinding).
- All `/api/*` endpoints require same-origin `Origin` and custom `X-PenTop-Client: 1` headers (blocks cross-site POSTs and refuses cross-origin `OPTIONS` preflights).
- Runs `agy` in read-only `--mode plan --sandbox` with a hard 90-second kill timeout.
- Serves static assets from a strict allowlist (`index.html`, `styles.css`, `js/`, `models/`, `vendor/ort/`, `vendor/fonts/`, `clips/`). Never serves `server.mjs`, `captures/`, `.claude/`, or `ml/`.
