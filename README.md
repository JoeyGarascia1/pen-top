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
4. Open **Settings → Camera → Calibrate Writing** and make the four short strokes it asks for. This step is optional but recommended.
5. Press **Record** (or `R`), write, then press **Stop**.
6. Click **Read Passage**. If you have the `agy` command-line tool installed, this uses Gemini. To stay offline, first turn off **Use Gemini 4 Neon when reading** in **Settings → Decoding**.

A 60 fps camera and a notebook tilted 45–60° give the best tracking.

## Privacy

- The server listens only on `127.0.0.1`.
- With the local reader, nothing leaves your computer.
- **The Gemini reader is on by default if the `agy` command-line tool is installed.** It sends an image of the reconstructed pen strokes, not camera video, to Google. Without `agy`, the app uses the local reader.
- Each image sent to Gemini is also saved in `captures/`. **Only the eight newest are kept**, and older ones are deleted automatically, so copy any you want to keep.
- Saved clips contain the full camera picture, including anything below the horizon line. Clips, captures and personal training samples stay on your computer and are ignored by git.

## The model

The local reader (**PenTop v4**) is a **4.94-million-parameter** hybrid `12-Conv + 2-Attention` continuous-ink neural network trained for this project. It reads the raw pen-top trajectory and 2D barrel tilt directly as a time series, not as an image.

- **Input (19 live-geometry features):** raw lever-0 pen-top steps, adaptive planted-wrist finger-pivot reconstruction, unit 2D barrel tilt and angular velocity, timing dwell, polarity correlation, and page pose (propped 45° vs. flat desk). No pen-up/down classifier or lever calibration is required.
- **Network:** 12 masked depthwise-separable convolutional blocks with squeeze-and-excitation (`hidden=288`) followed by 2 multi-head self-attention layers (`4` heads, `dim=224`) that attend across the entire line of writing.
- **Training data:** deduplicated BRUSH (real human handwriting), PenPal (synthetic handwriting), and PluColl (real handwriting with recorded in-air pen motion), passed through a 3D rigid-rod pinhole-camera simulator covering planted-wrist finger pivoting, sliding-wrist arm writing, flat and propped desks, rolling shutter, motion blur, and barrel-angle dropouts.
- **Output:** CTC character log-probabilities decoded by a prefix beam search that fuses a 46.7k-word list with a 5-gram character language model (`models/charlm.json`).

The exported FP16-storage ONNX model (`models/pentop-ctc.onnx`) is **9.5 MB** and runs locally in a Web Worker (`4.6–11.3 ms` per line in 4-thread CPU ORT; ~55–90 ms end-to-end in-browser including beam search). It does not distinguish capital letters from lowercase. See the [pipeline guide](docs/ML_PIPELINE.md#model) for training details.

## Accuracy

Results below are measured on the **sealed test split** (unseen BRUSH writers `160–169` + held-out PenPal style, never used during training or tuning) evaluated through the **exact live 2D browser geometry** with the app's unified 46.7k-word + 5-gram beam search. CER and WER are character and word error rates (lower is better).

| Live Browser Condition (Sealed Test Split) | Samples | v3 Beam CER | **v4 Beam CER** | **v4 Beam WER** |
| :--- | ---: | ---: | ---: | ---: |
| **Planted-wrist (45° camera) — Mean** | 531 | 84.1% | **6.6%** | 23.3% |
| &nbsp;&nbsp;↳ Unseen writers, unseen phrases | 81 | 82.4% | **16.3%** | 54.5% |
| &nbsp;&nbsp;↳ Everyday English (unseen writers) | 150 | 83.7% | **5.1%** | 17.1% |
| &nbsp;&nbsp;↳ Held-out PenPal handwriting style | 150 | 83.4% | **1.8%** | 7.5% |
| **Sliding-wrist (45° camera) — Mean** | 531 | 21.7% | **6.9%** | 24.2% |
| &nbsp;&nbsp;↳ Unseen writers, unseen phrases | 81 | 39.4% | **17.7%** | 59.8% |
| &nbsp;&nbsp;↳ Everyday English (unseen writers) | 150 | 22.5% | **5.4%** | 17.8% |
| &nbsp;&nbsp;↳ Held-out PenPal handwriting style | 150 | 5.0% | **2.4%** | 8.6% |
| **Planted-wrist Wild (random cam/hand/fps/dropouts) — Mean** | 531 | 88.3% | **18.5%** | 43.1% |
| **Sliding-wrist Wild (random cam/hand/fps/dropouts) — Mean** | 531 | 60.2% | **24.7%** | 53.4% |

Planted-wrist writing (where the wrist rests on the table during each word and the pen top pivots opposite to the nib) is how most people naturally write; v4 reduces live planted-wrist error by **12.7×** compared to v3 (`84.1% → 6.6%` CER).

All table metrics use recorded or synthetic pen strokes passed through the live 3D camera simulator. On flat desks viewed from a single low-angle laptop webcam (~15–20°), vertical strokes heavily foreshorten into depth; tilting the notebook to 45–60° or upgrading to dual-camera triangulation (see [Dual-Camera Stereo 3D Plan](docs/STEREO_3D_PLAN.md)) resolves that geometric limit.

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
  features-v4.js         19-channel live-geometry feature extractor (mirrors ml/features_v4.py)
  neural-recognizer.js   Client for the decoder worker
  neural-worker.js       Neural model and word + char 5-gram beam search, in a Web Worker
  recognizer.js          Template-matching fallback and Gemini client
  experiment-log.js      Accuracy log for your own tests
  simulator.js           3D rigid-rod finger-pivot demo mode
models/                  Trained v4 ONNX model, word list and char 5-gram language model
vendor/ort/              ONNX Runtime Web 1.20.1
vendor/fonts/            Self-hosted IBM Plex Sans & JetBrains Mono variable fonts
ml/                      Data prep, v4 training, ONNX export and personal fine-tuning scripts
docs/                    Technical documentation & Stereo 3D architecture plan
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md): tracking, reconstruction, decoding and server security
- [Machine learning pipeline](docs/ML_PIPELINE.md): data, training, export and personal fine-tuning
- [Optimization notes](docs/OPTIMIZATION_RESEARCH.md): development measurements and planned improvements
- [Dual-Camera Stereo 3D Plan](docs/STEREO_3D_PLAN.md): upcoming MacBook + iPhone USB-C metric 3D triangulation mode

## Licensing

**The trained model is for non-commercial use only.** It was trained on the BRUSH dataset, whose terms require this. `models/pentop-ctc.onnx` is shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The word list and the bundled runtime have their own licences. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details and dataset credits.

No licence has been chosen for PenTop's own source code yet.
