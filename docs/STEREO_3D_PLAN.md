# PenTop Dual-Camera Stereo 3D Implementation Plan (MacBook + iPhone)

> **Status:** **Phases S1, S2 & `v6-Stereo` COMPLETE & VERIFIED (Simulated)** — 11 synthetic 3D ground-truth gates (`node js/test-stereo.mjs --range=9001-9060`): **172 of 180 fresh seeds pass all 11** with the 10 s wave (5001-5060, 7001-7060, 9001-9060). The earlier "20/20" held only for the 20 built-in seeds, which had been used for tuning: with the 6 s wave, fresh seeds passed 88 of 120. The 20 built-in seeds now give 18 of 20, and the default seed fails: both misses are the 10-frame one-camera gap (one camera alone cannot always tell depth from tilt; with the 6 s wave 3 of 60 fresh seeds failed there too) (typical values: `0.55–0.81 mm` XY / `0.20–0.35 mm` Z / `95.7–100%` 2 mm pen-up F1 / 9-DOF RS de-skew / epipolar 1D re-lock `0.34 px` / dropped-frame BA resilience / lifted-ends L-stroke plane fit), 100/100 12-ch & 18-ch feature parity passed (`1.5e-14`), and dedicated **`PenTop v6-Stereo`** (`6.14M` params, `18-ch`, `T=640`, `SC-CTC + 3-RoPE-Attn + SwiGLU + LN`, `12.14 MB` FP16 ONNX, retrained on realistic hand motion over 469k drawings) benchmarked on **simulated** trajectories: **`7.9%` CER on 60 new sentences with an unseen realistic hand model** (`13.4%` with tracker drift on the 57m checkpoint, roughly half of `v5-Stereo`'s `16.4%` / `26.1%`), and after the extended 4-hour (`218,876`-line) retrain scores **`2.3%` std / `4.5%` wild / `2.9%` stress / `15.1%` severe stress / `3.7%` realistic hand-motion+drift** on sealed test (`5.0%` std / `9.2%` wild / `4.9%` stress / `20.2%` severe / `7.0%` motion on dev; joint 4-step calibration refinement + live Cam 2 FPS/drop telemetry + quality-weighted `v6-Stereo + v4r` & `--takes` double-take fusion enabled). Real-world dual-camera footage has not been scored yet; ready for live dual-camera capture, `ml/letter_test.py`, and `--stereo` personal fine-tuning.

---

## 1. Objective & Why Stereo Breaks the 1-Camera Ceiling

A single camera observes **3 numbers** per frame (`tx, ty, θ`) for **4 physical unknowns** (nib `x, y` + 3D pitch & roll), creating an irreducible ambiguity where a `1 mm` pen lift looks identical to a `~5 mm` stroke toward/away from the lens.

Adding an **iPhone (Continuity Camera via USB-C/Lightning)** alongside the **MacBook FaceTime HD webcam** gives **6 observations for 5 rigid-rod pen DOF** ($\mathbf{T} \in \mathbb{R}^3$, $\hat{\mathbf{d}} \in S^2$):
- Solves **true 3D pen-cap position $\mathbf{T}$** and **3D barrel direction $\hat{\mathbf{d}}$** directly in world space.
- Reconstructs **metric hidden nib `(x_mm, y_mm, z_mm)`** on the paper plane (**`~0.66 mm` XY / `~0.42 mm` Z** at `60°–75°` separation) — unlocking **flat, unpropped notebooks**, **planted-wrist finger writing**, and **`97–99%` geometric pen-up/down F1**.
- Gives **1 free geometric residual (`d_miss`)** on every frame that instantly detects mis-tracks, camera bumps, or accidental Center Stage activation.
- Strictly enforces **`0` paper pixels inspected** independently on **both** camera feeds.
- Fits comfortably on an **8 GB M1 MacBook** (`~6.5 ms` worst-case tick at 60 fps, `+55–85 MB` RAM; stereo and mono ONNX sessions are never loaded at the same time).

---

## 2. Physical Setup Specification (In-App Pre-Flight Guide)

| Parameter | Target | Reason |
| :--- | :--- | :--- |
| **Connection** | **USB-C / Lightning Continuity Camera** in **Chrome/Chromium** (macOS) | Low jitter (`20–45 ms`), `1280×720 @ 60 fps`, charges iPhone, keeps `server.mjs` strictly `127.0.0.1`. *(Safari/WebKit Bugs #238492 & #179363 kill/freeze Track 1 when opening a second local camera.)* |
| **Azimuth Separation $\alpha$** | **`60°–75°`** from MacBook webcam | Condition number $\kappa(\alpha) = \cot(\alpha/2) \in [1.30, 1.73]$; nib error `~0.66 mm XY / 0.42 mm Z`. Below `30°`, depth noise explodes; `90°` gains only `0.01 mm` over `75°`. |
| **Side (Handedness)** | **Front-left (`10:00–10:30`)** for right-handers; **front-right (`1:30–2:00`)** for left-handers | Keeps writing hand/wrist from occluding the upper pen barrel in Camera B. |
| **Distance** | **`35–45 cm`** (strictly `> 25 cm`, `< 60 cm`) | Closer than `25 cm` triggers iPhone Pro automatic **Macro** lens switch (destroying intrinsics); farther than `60 cm` shrinks the barrel below tracker width. |
| **Elevation** | **`20°–35°`** above desk (landscape on stand/mug) | `91%` of vertical pen lift projects directly onto iPhone Y, and the upper barrel clears the blindfold horizon with `0` paper pixels on both feeds. |
| **macOS Video Effects** | **Center Stage OFF**, **Portrait Mode OFF**, iPhone **screen locked** | Center Stage digitally pans/zooms (destroying extrinsics); Portrait blurs barrel edges; unlocking iPhone pauses Continuity Camera. |

---

## 3. Exact Mathematical Formulation (`js/stereo-engine.js`)

### 3.1 Camera Frame & Ray Conventions
Each camera $i \in \{1, 2\}$ (1 = MacBook, 2 = iPhone) uses standard computer-vision axes (`+X` right, `+Y` down, `+Z` forward out of lens), principal point $(c_{x,i}, c_{y,i}) = (W_i/2, H_i/2)$, and pinhole focal length $f_i$ (hardware priors: MacBook $f_1 \approx 0.785 W_1$ for ~65° HFOV; iPhone Main Wide $f_2 \approx 0.701 W_2$ for ~71° HFOV; Apple ISP already undistorts frames):

$$\mathbf{r}(x, y) = \operatorname{normalize}\!\left(\begin{bmatrix}(x - c_x)/f \\ (y - c_y)/f \\ 1\end{bmatrix}\right)$$

Camera 1 is the world origin: $O_1 = \mathbf{0}$, $R_1 = I$. Camera 2 sits at center $O_2 = -R^T \mathbf{t}$ with rotation $R$ mapping world→Cam 2 ($\mathbf{p}_2 = R\mathbf{p}_1 + \mathbf{t}$).

### 3.2 Asynchronous Frame Sync & Catmull-Rom Cubic Interpolation
MacBook FaceTime HD (`30 fps`, ~15 ms ISP lag) and iPhone Continuity Camera (`60 fps`, ~25–45 ms USB lag) run asynchronously with a constant transport offset $\Delta t_0 \in [-120, +120]\text{ ms}$. Uncorrected 30 ms lag at `300 mm/s` creates `9 mm` of 3D shear!
- Maintain a short ring buffer (`60` frames) of raw tracker outputs `(t, x, y, ux, uy, valid)` for both cameras using `metadata.captureTime ?? metadata.presentationTime ?? now`.
- Resample the slower stream (Cam 1, `30 fps`) onto `t_target = t_2 - Δt_0*` using **4-point Catmull-Rom cubic interpolation** (drops 33 ms chord sag on 5 Hz strokes from `0.67 mm` linear → **`< 0.05 mm`**), renormalizing `(ux, uy)` after interpolation.
- Live mode uses a 1-frame (`~33 ms`) lookahead buffer; post-recording offline pass uses exact centered 4-point Catmull-Rom across the whole line.

### 3.3 Cap-Ray + Barrel-Plane 3D Reconstruction (Zero Aperture Error!)
Point-only triangulation of a second barrel point fails because a plain cylinder has no longitudinal texture. Instead:
1. **3D Cap Position $\mathbf{T}$ (midpoint of closest approach of cap rays):**
   - Apply calibrated 1-DOF click-height offset $\Delta u_2$ along Cam 2's barrel axis: $(x'_2, y'_2) = (x_2 + \Delta u_2 u_{x,2},\; y_2 + \Delta u_2 u_{y,2})$.
   - World rays: $\mathbf{v}_1 = \mathbf{r}_1(x_1, y_1)$ from $O_1$, $\mathbf{v}_2 = R^T \mathbf{r}_2(x'_2, y'_2)$ from $O_2$.
   - Solve $2\times 2$ closest-approach parameters $(\lambda_1, \lambda_2)$:
     $$\mathbf{P}_1 = O_1 + \lambda_1 \mathbf{v}_1, \quad \mathbf{P}_2 = O_2 + \lambda_2 \mathbf{v}_2, \quad \mathbf{T} = \tfrac{1}{2}(\mathbf{P}_1 + \mathbf{P}_2), \quad d_{\text{miss}} = \|\mathbf{P}_1 - \mathbf{P}_2\|$$
2. **3D Barrel Direction $\hat{\mathbf{d}}$ (intersection of two 3D barrel planes):**
   - Pick a second image point along each detected barrel line: $\mathbf{q}_i = (x_i + 40\,u_{x,i},\; y_i + 40\,u_{y,i})$ (strictly geometric — never assumed to be the same physical 3D point!).
   - World barrel-plane normals:
     $$\mathbf{n}_1 = \operatorname{normalize}\!\big(\mathbf{v}_1 \times \mathbf{r}_1(\mathbf{q}_1)\big), \qquad \mathbf{n}_2 = \operatorname{normalize}\!\big(\mathbf{v}_2 \times R^T \mathbf{r}_2(\mathbf{q}_2)\big)$$
   - Plane intersection line: $\hat{\mathbf{d}} = \operatorname{normalize}(\mathbf{n}_1 \times \mathbf{n}_2)$.
   - **Exact sign disambiguation (always points DOWN toward nib):** flip $\hat{\mathbf{d}} \leftarrow -\hat{\mathbf{d}}$ if $\hat{\mathbf{d}} \cdot (\mathbf{r}_1(\mathbf{q}_1) - \mathbf{v}_1) < 0$.
3. **3D Nib & Metric Page Projection:**
   $$\mathbf{N} = \mathbf{T} + L_u \hat{\mathbf{d}}$$
   $$x_{\text{mm}} = s \cdot (\mathbf{N} - \mathbf{p}_0) \cdot \hat{\mathbf{e}}_x, \qquad y_{\text{mm}} = s \cdot (\mathbf{N} - \mathbf{p}_0) \cdot \hat{\mathbf{e}}_y, \qquad z_{\text{mm}} = s \cdot (\mathbf{N} - \mathbf{p}_0) \cdot \hat{\mathbf{n}}_p$$
   where $s = 140\text{ mm} / L_u$ maps stereo baseline units to millimeters and `penDown = z_mm < zThresh`.

### 3.4 Plane-Constrained 1-Camera Fallback & Drift Watchdog
- **Brief 1-camera dropout (1–15 frames, or `d_miss > 3.5 mm`):**
  - The surviving camera still defines a 3D cap ray $O_i + \lambda \mathbf{v}_i$ and 3D barrel plane $\Pi_{\text{barrel},i}$.
  - Hold the slow-varying out-of-plane lean component $\hat{\mathbf{d}}_{\text{prev}}$ projected onto $\Pi_{\text{barrel},i}$ (re-normalized) and intersect the constrained nib ray with the calibrated paper plane $\Pi_{\text{paper}}$ (`z_mm = 0`, `zValid = false`, `fallback = true`) → maintains `~1.0–1.5 mm` continuity without stroke gaps!
- **Bump / Center Stage Watchdog:**
  - If both trackers report `confidence >= 80%` yet `d_miss > 4.0 mm` for `15+` consecutive frames, display a non-blocking banner: *"Camera moved or Center Stage active — Re-calibrate (16s)"*.

---

## 4. Zero-Checkerboard 16-Second Stereo Calibration (`StereoCalibrator`)

> **Persistence Rule:** Never silently reuse yesterday's stereo extrinsics `(R, t)` (moving a laptop lid by `2°` invalidates them). On startup, either pass a 10-frame live epipolar check (`median d_miss < 2.0 mm`) against the session calibration or prompt the 16-second 4-step wizard.

1. **Step 1 — 3D Pen Wave (10 s, strictly above both blindfold horizons):**
   - Why 10 s: with 6 s the time offset is known only to about 0.8 ms (median; 0.26 ms with 10 s) and 44 of 60 fresh seeds pass; with 10 s, 172 of 180. Giving the time offset exactly changes nothing (44 of 60) and the fit never ended in a wrong valley (0 of 40), so more starting points do not help: it is a matter of data.
   - User waves the locked pen cap in a ~20 cm 3D figure-8 / helix (left-right, up-down, toward-away).
   - Sweep $\Delta t_0 \in [-120, +120]\text{ ms}$ (2 ms grid + parabolic refinement) minimizing Sampson epipolar error → solves $\Delta t_0^*$ to `±1 ms`.
   - Hartley-normalized 8-point + RANSAC (500 iters) → Essential Matrix $E$ → SVD to $(R, \hat{\mathbf{t}})$ + 4-solution cheirality check.
   - Verify 3D volume non-degeneracy ($\sigma_3 / \sigma_1 > 0.15$).
   - Run lightweight Levenberg–Marquardt BA (~20 ms in JS) optimizing $(R, \hat{\mathbf{t}}, \Delta u_2)$ (and optionally bounded `±12%` refinement of $(f_1, f_2)$) over the inliers.
2. **Step 2 — Nib-Pinned Pivot (2 s, nib stationary on hidden paper):**
   - User plants the pen nib on one spot on the hidden paper and swirls the top in a ~20° circle.
   - Closed-form pen length in stereo units:
     $$L_u = -\frac{\sum_k (\mathbf{T}_k - \bar{\mathbf{T}}) \cdot (\hat{\mathbf{d}}_k - \bar{\mathbf{d}})}{\sum_k \|\hat{\mathbf{d}}_k - \bar{\mathbf{d}}\|^2}$$
   - Reject if angular swing std `< 3°` or residual $> 4\text{ mm}$ equivalent (prompts quick retry).
3. **Step 3 — Draw an "L" on Hidden Paper (4 s: Left→Right, then Top→Bottom):**
   - 3×3 SVD on 3D nib points $\{\mathbf{N}_k\}$ → plane normal $\hat{\mathbf{n}}_p$ (oriented so $\hat{\mathbf{n}}_p \cdot (O_1 - \bar{\mathbf{N}}) > 0$, i.e., pointing toward the cameras) and origin $\mathbf{p}_0 = \bar{\mathbf{N}}$.
   - First stroke (Left→Right) projected onto plane → $\hat{\mathbf{e}}_x$; second stroke disambiguates sign of $\hat{\mathbf{e}}_y = \pm(\hat{\mathbf{n}}_p \times \hat{\mathbf{e}}_x)$ so page-down is always `+y`.
   - Auto lift threshold: `zThresh = Math.max(0.9, 3.0 * sigma_z_mm)` (clamped `[0.9, 2.5]` mm).
   - Display calibration badge: e.g. `3D Locked · 68° · ±0.41 mm · Δt 34 ms`.

---

## 5. Exact Codebase Touchpoints & Contracts

### Phase S1 — Dual-Camera Capture, Stereo Engine & Zero-Retrain Validation

1. **`js/pen-pose-tracker.js` (resolution-invariant safeguard):**
   - Add resolution scale `s = this.hdW / 1280` (for `len`, `searchR`, `lostR`, `findBarrel` width range) so if macOS Continuity Camera delivers `1920×1080` instead of `1280×720`, tracking behaves identically.
2. **New `js/stereo-engine.js`:**
   - Exports `StereoCalibrator` and `StereoReconstructor` (pure ES module, zero DOM dependencies so it runs identically in browser and Node tests!).
3. **`js/kinematics.js`:**
   - Add `ingestStereoSample({ xMm, yMm, zMm, penDown, zValid, missMm, fallback, t })` storing `line.mode = 'stereo'` and raw stereo samples `{ xMm, yMm, zMm, rawPenDown, zValid, t, gap }`.
   - In `getProcessedLinePoints(line, source, opts)`: when `line.mode === 'stereo'`, return normalized metric page coordinates directly (bypassing `mapSampleToPage`, `mirrorX`, `invertY`, `yGain`, `leverLengthPx`, and `applyViterbiPenUpHmm`!).
   - In `stopRecording()`: run `splitWrittenLines` with `mirrorX: false` when `line.mode === 'stereo'` (since stereo `xMm` is already oriented left→right!).
4. **`index.html`, `styles.css`, `js/app.js`:**
   - Add opt-in **`+ 2nd Camera (3D)`** toggle + `#selStereoCamera` dropdown + secondary `<video id="stereoVideo">` and `<canvas id="stereoCanvas">` (side-by-side when active, hidden when single-cam) with independent draggable blindfold horizon (`stereoBlindfoldRatio`, `0` paper pixels on both feeds).
   - Pin both cameras explicitly via `{ deviceId: { exact }, width: { ideal: 1280, max: 1280 }, height: { ideal: 720, max: 720 }, frameRate: { ideal: 60 } }`.
   - **Safari Dual-Cam Guard:** listen for `track1.onended` / `track1.onmute` right after opening Cam 2; if triggered, surface a clear prompt recommending Chrome on macOS for wired Continuity Camera dual-stream support.
   - Add the 16-second 4-step Stereo Calibration HUD right in the camera panel + live `d_miss` watchdog pill.
   - **Zero-Retrain Decoding:**
     - Gemini 4 Neon reads the crisp metric stereo passage PNG immediately.
     - Local Neural CTC receives metric stereo `(x, y)` with `shaft_u = None` (single pass, no lever sweep) until Phase S2's dedicated stereo model is trained.
5. **`server.mjs`:**
   - Whitelist optional `stereoRawLines` (both cameras' raw `(tx, ty, ux, uy, t)` + stereo calibration summary) in `POST /api/training-sample` so real dual-camera recordings can be collected cleanly for benchmarking & fine-tuning.

### Phase S2 — Dedicated `PenTop v4-Stereo` Model (~60 min M1 MPS Training)

1. **`ml/sim_stereo.py` & `ml/features_stereo.py` + `js/features-stereo.js`:**
   - 12-channel metric nib + height feature vector (exact Python ↔ JS parity verified by unit test):
     `[dx/H, dy/H, y_rel, cos, sin, cos_turn, sin_turn, log_speed, dwell, z_mm/H, dz_mm/H, soft_pen_down]`
     where `soft_pen_down = 1 / (1 + exp((z_mm - z_thresh) / 0.4))`.
   - Simulate realistic dual-camera stereo across $\alpha \in [35^\circ, 90^\circ]$, pixel/angle noise, rolling shutter (`20 ms` Cam 1 vs `10 ms` Cam 2), residual `±2 ms` sync jitter, `±0.5 mm` plane residual, `±8%` pen-length error, and `5–10%` single-camera fallback spans (`zValid = False`).
   - Train on clean deduplicated **BRUSH + PenPal + PluColl (39,475 real in-air trajectories!)**.
2. **Training & Export:**
   - Train via `ml/train_v4.py --sim sim_stereo --data loader_v4 --minutes 60 --model '{"tail":"attn","tail_layers":2,"heads":4,"inter_ctc":6}'` → export `models/pentop-v4-stereo.onnx` (`~7–9 MB` FP16-storage) + `models/pentop-v4-stereo-meta.json`.
   - Target held-out accuracy: **`~3.5–6.0%` CER / `~12–20%` WER** on unseen BRUSH writers/phrases, **`~1.2–2.5%` CER** on PenPal, **`97–99%` pen-up F1**.
3. **Worker Dual-Model Auto-Switch (`js/neural-worker.js`, `js/neural-recognizer.js`):**
   - Extend Worker `init({ mode: 'mono' | 'stereo', loadLexicon })`: when switching modes, **explicitly `session.release()` the previous ORT session first** before loading the other model so peak RAM stays `~350–400 MB` (never doubles to 800 MB on 8 GB M1!).
   - Pack stereo lines as compact stride-5 `Float32Array` `[xMm, yMm, zMm, tRelMs, flags]` (with `t0` subtracted before Float32 packing).

### Phase S3 — Optional LAN WebRTC Companion (Future / Only If Needed)
- Strictly opt-in `/cam.html` + local WebRTC signaling (for Windows/Android/Safari users who cannot run macOS Continuity Camera in Chrome). Disabled by default so `server.mjs` remains `127.0.0.1`-only.

---

## 6. Automated Verification Plan (Before Touching Hardware)

1. **Synthetic 3D Stereo Harness (`js/test-stereo.mjs` in Node):**
   - Generate ground-truth 3D trajectories (known `(R, t)` at `65°`, `Δt_0 = 37 ms`, click offset `Δu_2 = 6 px`, `L = 140 mm`, flat & tilted paper planes, `30 fps` Cam 1 + `60 fps` Cam 2, `0.65 px / 0.25°` noise, plus a 10-frame Cam 2 occlusion and a `2°` bump perturbation).
   - **Pass Gates:**
     - `|Δt_0_est - 37| <= 1.5 ms`
     - `|L_est - 140| / 140 <= 0.03`
     - Nib reconstruction RMS `< 0.9 mm` XY and `< 0.55 mm` Z
     - Geometric pen-up F1 `>= 96%` on `2 mm` lifts
     - 1-camera fallback continuity `< 1.8 mm` RMS across 10-frame occlusion
     - `d_miss` watchdog fires within 15 frames on a `2°` camera bump
2. **Feature Parity Test (`ml/test_stereo_parity.py`):**
   - Verify `ml/features_stereo.py` and `js/features-stereo.js` match within `< 1e-4` across 100 random & edge-case stereo lines.
3. **Live Hardware Smoke Test (MacBook + iPhone USB-C in Chrome):**
   - Confirm `0` console errors, `0` paper pixels on both feeds, dual `rVFC` steady at `30 fps + 60 fps`, 16 s calibration `< 1.0 mm` residual, and clean mode switching without RAM growth.
