# PenTop

PenTop reads handwriting without looking at the page. A webcam watches only the top of an ordinary pen, and PenTop reconstructs what was written from how the pen top moves.

It started as a science project with one question: can a computer read handwritten sentences while the paper is hidden from view?

![PenTop's dark optical workbench. On the left, a simulated 3D finger-pivot pen moves strictly above the Optical Exclusion Zone (0 paper pixels inspected). On the right, the local PenTop v4 neural model decodes the blindfolded trace in ~85 ms.](docs/images/demo.png)

*The built-in 3D finger-pivot demo using the local PenTop v4 neural reader.*

- **No special pen.** It tracks the cap and upper barrel of a plain pen, with no markers or sensors.
- **Runs in the browser.** Tracking and the neural decoder run locally, and the server has no npm dependencies.
- **Two readers.** A small handwriting model runs offline. Gemini can optionally read the reconstructed passage as an image.

## Quick start

You need [Node.js](https://nodejs.org) 20 or newer, and Chrome or Safari.

```bash
git clone https://github.com/JoeyGarascia1/pen-top.git
cd pen-top
node server.mjs
```

Open <http://localhost:4173>. To use another port, run `PORT=5000 node server.mjs`.

To try it without a camera, switch the input to **Demo** and press **Write Blind Demo**. The passage is read automatically at the end. The local reader gets the two-line sample right, but makes some mistakes on the three-line one.

To use your own pen:

1. Choose **Webcam** and start the camera.
2. Drag the horizon line down to the top edge of your notebook, so the paper sits below it.
3. Click the top of your pen to lock the tracker onto it.
4. Press **Record** (or `R`), write, then press **Stop**. *(Optional: **Settings → Camera → Calibrate Writing** aligns the visual Passage Sheet and Gemini PNG export; single-camera `PenTop v4` reads raw pen-top geometry directly and ignores that transform.)*
5. Click **Read Passage**. If you have the `agy` command-line tool installed, this uses Gemini. To stay offline, first turn off **Use Gemini 4 Neon when reading** in **Settings → Decoding**.

A 60 fps camera and a notebook tilted 45–60° give the best single-camera tracking. For flat, unpropped notebooks, enable **+ 2nd Cam (3D)** with an iPhone over USB-C in Chrome (turn **Center Stage OFF** and use the iPhone's main camera, placed 60°–75° to the side).

## Privacy

- The server listens only on `127.0.0.1`.
- With the local reader, nothing leaves your computer.
- **The Gemini reader is on by default if the `agy` command-line tool is installed.** It sends an image of the reconstructed pen strokes, not camera video, to Google. Without `agy`, the app uses the local reader.
- Each image sent to Gemini is also saved in `captures/`. **Only the eight newest are kept**, and older ones are deleted automatically, so copy any you want to keep.
- Saved clips contain the full camera picture, including anything below the horizon line. Clips, captures and personal training samples stay on your computer and are ignored by git.

## The models

PenTop ships with two local continuous-ink neural CTC models (the Web Worker loads only one at a time and calls `session.release()` before switching so browser RAM never doubles):

- **Single-camera (`PenTop v4`, `models/pentop-ctc.onnx`, `4.94M` params, `9.47 MB` FP16, `19` features):** `12-Conv SE + 2-Attention` (`maxSteps=448`), trained on BRUSH, PenPal, and PluColl. Reads raw lever-0 pen-top trajectories, adaptive planted-wrist finger-pivot reconstruction, unit 2D barrel tilt and angular velocity, timing dwell, polarity correlation, and page pose (propped 45° vs. flat desk). Runs locally in `4.6–11.3 ms` per line in 4-thread CPU ORT.
- **Dual-camera Stereo 3D (`PenTop v5-Stereo`, `models/pentop-v4-stereo.onnx`, `6.14M` params, `12.14 MB` FP16, `18` features):** `12-Conv SE + SC-CTC(4,8) + 3-RoPE-Attention + SwiGLU + LayerNorm` (`maxSteps=640`, trained with `CR-CTC`). Trained on **469,454 drawings (98.56M points)** across deduplicated BRUSH, 50k PenPal, PluColl (real recorded in-air strokes), UNIPEN `train_r01_v07` (804 writers with real `.PEN_UP` air strokes), MathWriting 2024 digits/symbols, and UJIpenchars2 (60 writers). Automatically activates when **+ 2nd Cam (3D)** is calibrated (MacBook webcam + iPhone Continuity Camera over USB-C in Chrome). Consumes triangulated metric `(x_mm, y_mm, z_mm)` nib trajectories, median-centered 3D barrel orientation & angular velocity, soft geometric pen-down height, and continuous triangulation quality directly (`7.9–23.6 ms` per line in 4-thread CPU ORT), unlocking flat, unpropped notebooks and **`97.7%`** simulated pen-down F1.
- **Decoding & confidence guard:** Output CTC log-probabilities are decoded by a unified prefix beam search fusing a scrubbed **35.1k-word lexicon** (`models/lexicon-50k.json`) with a 5-gram character LM (`models/charlm.json`) and frame-entropy confidence-gated LM scaling, plus a beam-score-per-character low-confidence warning to flag unreadable lines. Neither model distinguishes capital letters from lowercase. See [ML_PIPELINE.md](docs/ML_PIPELINE.md) for full details.

## Simulated benchmarks

> **Important:** Every number in the table below is measured on **simulated** camera trajectories (recorded or synthetic tablet strokes passed through our 3D camera / stereo simulators). **Real-world dual-camera handwriting has not been scored yet**, and on 4 real single-camera clips, unadapted `PenTop v4` currently gets **79–84% CER** (essentially chance on whole lines, due to slower pause-heavy timing, reach-back motion, and tracker drift) until retrained on realistic motion and fine-tuned on real recordings.

Results below use the app's unified 35.1k-word + 5-gram entropy-gated beam search across three unseen-writer subsets (BRUSH writers `150–159` = **dev**, `388` lines; BRUSH writers `160–169` = **sealed test**, `381` lines; plus held-out PenPal styles). Both splits are quoted because writer difficulty varies substantially across splits. CER and WER are character and word error rates (lower is better).

| Condition (Simulated, Unseen Writers) | Model | Dev CER / WER | **Test CER / WER** |
| :--- | :--- | ---: | ---: |
| **Dual-Cam Stereo 3D (65° MacBook + iPhone) — Mean** | **`v5-Stereo`** | 5.4% / 20.1% | **2.3% / 11.4%** |
| &nbsp;&nbsp;↳ Unseen writers, random/OOV phrases *(34% in-vocab)* | `v5-Stereo` | — | **4.4% / 23.6%** |
| &nbsp;&nbsp;↳ Everyday English *(top-2.5k in-vocab stitched words)* | `v5-Stereo` | — | **1.7% / 6.8%** |
| &nbsp;&nbsp;↳ Held-out PenPal synthetic style | `v5-Stereo` | — | **0.8% / 3.9%** |
| **Dual-Cam Stereo 3D Wild (38°–88°, RS shear, `Lu` err, 1-cam occlusions)** | **`v5-Stereo`** | 9.1% / 29.4% | **4.5% / 18.1%** |
| **Dual-Cam Stereo 3D Stress (still hand + 3% `Lu` + 4 ms sync + 1° plane)** | `v5-Stereo` | 8.9% / 30.9% | **4.3% / 19.6%** |
| **Dual-Cam Stereo 3D Severe Stress (above + tracking dropouts + 2× noise)** | `v5-Stereo` | 27.2% / 67.2% | **20.9% / 61.1%** |
| **Single-Cam Planted-wrist (45° camera) — Mean (unseen)** | `v4` | 14.8% / — | **8.4% / 27.4%** |
| **Single-Cam Sliding-wrist (45° camera) — Mean (unseen)** | `v4` | — | **9.5% / 30.2%** |
| **Single-Cam Planted-wrist Wild (random cam/hand/fps/dropouts)** | `v4` | — | **19.3% / 42.3%** |

*Notes on benchmark realism:* "Everyday English" lines stitch 2–4 words drawn from the top 2,500 words in the lexicon (removing those words from the lexicon raises test CER from `1.7%` to `7.0%`), and "Unseen phrases" contains many out-of-vocabulary / gibberish strings. Real-world accuracy depends strongly on limiting slow tracker drift, turning **Center Stage OFF**, and adapting to real writing cadence via the **Personal Fine-Tuning Deck** (`ml/finetune_personal.py`). On flat desks viewed from a single low-angle laptop webcam (~15–20°), vertical strokes heavily foreshorten into depth; tilting the notebook to 45–60° or enabling **+ 2nd Cam (3D)** with an iPhone over USB-C (see [Dual-Camera Stereo 3D Guide](docs/STEREO_3D_PLAN.md)) addresses that geometric limit.

## Project layout

```text
index.html, styles.css   App interface
server.mjs               Local web server and Gemini bridge
js/
  app.js                 Main controller
  pen-pose-tracker.js    Barrel-patch (x, y, angle) pen-top tracker
  direct-hd-tracker.js   Legacy 15x15 spot + barrel-edge tracker
  line-splitter.js       Post-recording multi-line return-sweep splitter
  vision-engine.js       Fallback tracker
  kinematics.js          Calibration, adaptive 3D rebuild, HMM lifts and sheet rendering
  stereo-engine.js       Dual-camera 3D Stereo calibration, RS de-skew, 11-state IEKF+RTS & epipolar re-lock
  features-v4.js         19-channel monocular feature extractor (mirrors ml/features_v4.py)
  features-stereo.js     12/18-channel metric Stereo 3D feature extractor (mirrors ml/features_stereo.py)
  neural-recognizer.js   Client for the decoder worker (auto-swaps mono/stereo ONNX + Stereo Deep Read)
  neural-worker.js       Neural models and word + char 5-gram entropy-gated beam search, in a Web Worker
  recognizer.js          Template-matching fallback and Gemini client
  experiment-log.js      Accuracy log for your own tests
  simulator.js           3D rigid-rod finger-pivot demo mode
models/                  Trained v4 & v5-Stereo ONNX models, scrubbed 35.1k word list and char 5-gram LM
vendor/ort/              ONNX Runtime Web 1.20.1
vendor/fonts/            Self-hosted IBM Plex Sans & JetBrains Mono variable fonts
ml/                      Data prep, v4 training, ONNX export and personal fine-tuning scripts
docs/                    Technical documentation & Stereo 3D architecture plan
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md): tracking, reconstruction, decoding and server security
- [Machine learning pipeline](docs/ML_PIPELINE.md): data, training, export and personal fine-tuning
- [Optimization notes](docs/OPTIMIZATION_RESEARCH.md): development measurements and planned improvements
- [Dual-Camera Stereo 3D Guide](docs/STEREO_3D_PLAN.md): MacBook + iPhone USB-C metric 3D triangulation & `PenTop v4-Stereo` architecture

## Licensing

**The trained models are for non-commercial use only.** They were trained on datasets whose terms prohibit commercial use (including BRUSH, UNIPEN, and MathWriting 2024):

- `models/pentop-v4-stereo.onnx` (`v5-Stereo`): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (ShareAlike adopted conservatively because MathWriting 2024 is CC BY-NC-SA 4.0).
- `models/pentop-ctc.onnx` (`v4` mono): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The word list, character LM, fonts, and bundled runtime have their own licences. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full dataset credits and citations.

No licence has been chosen for PenTop's own source code yet.
