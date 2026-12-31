# PenTop

![PenTop's two-camera 3D mode. Two camera pictures follow the top of a pen, with everything below a red line blacked out. The sentence appears on the passage sheet as it is written, and the local model reads it as "we should meet at the coffee shop".](docs/images/pentop-demo.webp)

*Two-camera 3D mode, read by the local model. The pen and both cameras are **simulated**. In a separate run of six sentences, two were read perfectly and the other four had one to three wrong characters. [Download the sharper MP4](https://github.com/JoeyGarascia1/pen-top/raw/main/docs/images/pentop-demo.mp4) (4.9 MB).*

PenTop reads handwriting without looking at the page. A webcam watches only the top of an ordinary pen, and PenTop reconstructs what was written from how the pen top moves.

It started as a science project with one question: can a computer read handwritten sentences while the paper is hidden from view?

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

To try it without a camera, switch the input to **Demo** and press **Write Blind Demo**. The passage is read automatically at the end. This one-camera demo still makes mistakes, even on the two-line sample.

![PenTop's dark optical workbench. On the left, a simulated 3D finger-pivot pen moves strictly above the Optical Exclusion Zone (0 paper pixels inspected). On the right, the local PenTop v4 neural model decodes the blindfolded trace in ~85 ms.](docs/images/demo.png)

*The built-in one-camera demo, using the local PenTop v4 neural reader.*

To use your own pen:

1. Choose **Webcam** and start the camera.
2. Drag the horizon line down to the top edge of your notebook, so the paper sits below it.
3. Click the top of your pen to lock the tracker onto it.
4. Press **Record** (or `R`), write, then press **Stop**. *(Optional: **Settings → Camera → Calibrate Writing** aligns the visual Passage Sheet and Gemini PNG export; single-camera `PenTop v4` reads raw pen-top geometry directly and ignores that transform.)*
5. Click **Read Passage** (or `D`) to decode offline with the local neural reader and clickable Top-5 Word Picker. *(To use Gemini 4 Neon via your signed-in local `agy` CLI instead, enable **Use Gemini 4 Neon when reading** in **Settings → Decoding**.)*

A 60 fps camera and a notebook tilted 45–60° give the best single-camera tracking. For flat, unpropped notebooks, enable **+ 2nd Cam (3D)** with an iPhone over USB-C in Chrome (turn **Center Stage OFF** and use the iPhone's main camera, placed 60°–75° to the side; use **`Space`** to advance the 4 calibration steps hands-free, and toggle the non-modal **Filming Deck** HUD in the top bar for recording multi-line fine-tuning sessions).

## Privacy

- The server listens only on `127.0.0.1`.
- **With the default local neural reader, nothing leaves your computer.**
- **Gemini 4 Neon is off by default.** If you enable it in **Settings → Decoding** and have the `agy` CLI installed, it sends an image of the reconstructed pen strokes (not camera video) to Google.
- Each image sent to Gemini is also saved in `captures/`. **Only the eight newest are kept**, and older ones are deleted automatically, so copy any you want to keep.
- Saved clips contain the full camera picture, including anything below the horizon line. Clips, captures and personal training samples stay on your computer and are ignored by git.

## The models

PenTop ships with two local continuous-ink neural CTC models (in Stereo 3D mode, PenTop can run quality-weighted dual-model fusion combining `v6-Stereo` with `v4r` on Camera 1, toggleable in Settings, and also supports `--takes` double-take fusion in `ml/score_samples.mjs`):

- **Single-camera (`PenTop v4r`, `models/pentop-ctc.onnx`, `4.94M` params, `9.47 MB` FP16, `19` features):** `12-Conv SE + 2-Attention` (`maxSteps=448`), retrained on realistic hand motion (`ml/hand_motion.py`, `ml/plug_v4r.py`) over BRUSH, PenPal, and PluColl. Reads raw lever-0 pen-top trajectories, adaptive planted-wrist finger-pivot reconstruction, unit 2D barrel tilt and angular velocity, timing dwell, polarity correlation, and page pose (propped 45° vs. flat desk). Runs locally in `4.6–11.3 ms` per line in 4-thread CPU ORT.
- **Dual-camera Stereo 3D (`PenTop v6-Stereo`, `models/pentop-v4-stereo.onnx`, `6.14M` params, `12.14 MB` FP16, `18` features):** `12-Conv SE + SC-CTC(4,8) + 3-RoPE-Attention + SwiGLU + LayerNorm` (`maxSteps=640`, retrained on realistic hand motion via `ml/hand_motion.py` + `ml/sim_stereo_v6.py`). Built on **469,454 drawings (98.56M points)** across deduplicated BRUSH, 50k PenPal, PluColl (real recorded in-air strokes), UNIPEN `train_r01_v07` (804 writers with real `.PEN_UP` air strokes), MathWriting 2024 digits/symbols, and UJIpenchars2 (60 writers). Automatically activates when **+ 2nd Cam (3D)** is calibrated (MacBook webcam + iPhone Continuity Camera over USB-C in Chrome, 10 s 3D wave + live slip warning). Consumes triangulated metric `(x_mm, y_mm, z_mm)` nib trajectories, median-centered 3D barrel orientation & angular velocity, soft geometric pen-down height, and continuous triangulation quality directly (`7.9–23.6 ms` per line in 4-thread CPU ORT), roughly halving errors on unseen realistic hand motion (`16.4% → 7.9%` CER) vs. `v5-Stereo`.
- **Decoding, word bigrams & interactive uncertainty:** Output CTC log-probabilities are decoded by a unified prefix beam search fusing a clean **30k-word written-English lexicon** (`models/lexicon-50k.json`), a **450k-entry CSR Modified Kneser-Ney word bigram + `</s>` EOS LM** (`models/wordlm.bin`, `1.73 MB` raw / `1.49 MB` worker RAM), a 0-KB geometric `<NUM>` digit class, and a prose-trained 5-gram character backoff LM (`models/charlm.json`, `214k` entries) with frame-entropy confidence-gated LM scaling, plus a recalibrated low-confidence guard and per-word blank-marginalized Tsallis ($\alpha=2$) uncertainty + clickable Top-5 Word Confusion Network picker. Neither model distinguishes capital letters from lowercase. See [ML_PIPELINE.md](docs/ML_PIPELINE.md) for full details.

## Simulated benchmarks

> **Important:** Every number in the table below is measured on **simulated** camera trajectories (recorded or synthetic tablet strokes passed through our 3D camera / stereo simulators). **Real-world dual-camera handwriting has not been scored yet**, and on 4 real single-camera clips, the new unadapted `PenTop v4r` one-camera model still gets **66–75% CER** (improved from `79–84%` on `v4`, with weak rank signal above chance, but not yet reliably readable from one camera without real two-camera capture and fine-tuning).

Results below use the app's unified 30k-word + 450k CSR word bigram (`</s>` EOS) + `<NUM>` + prose 5-gram beam search (verified 100% bit-identical between Python and browser JS across 395/395 readings). Rows marked *(pre-bigram)* are from the earlier 35.1k unigram benchmark sweep; the prose lexicon + `PTWLM002` word/EOS bigram + prose char-LM decoder further reduced sealed-test `penpal` WER (`v6-Stereo` `4.69% → 4.10%` mean across std/wild/motion, hitting `0.96% CER / 3.93% WER` on `motion`; `v4r` `29.07% → 27.97%`) and `oov_digits` (`v6-Stereo` `8.00/23.27% → 6.36/19.08%`; `v4r` `38.60/67.91% → 37.81/65.69%`). Both splits are quoted because writer difficulty varies substantially across splits. CER and WER are character and word error rates (lower is better).

| Condition (Simulated, Unseen Writers) | Model | Dev CER / WER | **Test CER / WER** |
| :--- | :--- | ---: | ---: |
| **Dual-Cam Stereo 3D — New sentences, unseen realistic hand model (60 lines)** *(57m v6)* | **`v6-Stereo`** | — | **7.9% CER** *(vs. 16.4% v5)* |
| &nbsp;&nbsp;↳ Same unseen hand model + tracker drift (60 lines) *(57m v6)* | **`v6-Stereo`** | — | **13.4% CER** *(vs. 26.1% v5)* |
| **Dual-Cam Stereo 3D (65° MacBook + iPhone, legacy clean sim) — Mean** *(4h retrain)* | **`v6-Stereo`** | **5.0% / 18.8%** | **2.3% / 11.6%** |
| &nbsp;&nbsp;↳ Wild (38°–88°, RS shear, `Lu` err, 1-cam occlusions) | **`v6-Stereo`** | **9.2% / 28.0%** | **4.5% / 18.8%** |
| &nbsp;&nbsp;↳ Stress (still hand + 3% `Lu` + 4 ms sync + 1° plane) | **`v6-Stereo`** | **4.9% / 18.6%** | **2.9% / 14.3%** *(vs. 4.3% v5)* |
| &nbsp;&nbsp;↳ Severe Stress (above + tracking dropouts + 2× noise) | **`v6-Stereo`** | **20.2% / 49.8%** | **15.1% / 42.2%** *(vs. 20.9% v5)* |
| &nbsp;&nbsp;↳ Realistic hand motion + tracker drift (`sim_stereo_v6` `motion` view) | **`v6-Stereo`** | **7.0% / 23.1%** | **3.7% / 17.3%** |
| **Dual-Cam Stereo 3D (legacy clean sim, previous model) — Mean** | `v5-Stereo` | 5.4% / 20.1% | 2.3% / 11.4% |
| **Single-Cam — New sentences, unseen realistic hand model (60 lines)** | **`v4r`** | — | **29.3% CER** *(vs. 37.9% v4)* |
| **Single-Cam Planted-wrist (45° camera, legacy sim) — Mean** | **`v4r`** | — | **10.4% / 32.7%** *(vs. 8.4% v4)* |
| **Single-Cam Sliding-wrist (45° camera, legacy sim) — Mean** | **`v4r`** | — | **10.4% / 34.1%** *(vs. 9.5% v4)* |
| **Single-Cam Planted-wrist Wild** | **`v4r`** | 32.1% / 61.7% | **22.7% / 49.5%** *(vs. 19.3% v4)* |

*Notes on benchmark realism:* "Everyday English" lines in the legacy suite stitch 2–4 words drawn from the top 2,500 words in the lexicon (removing those words from the lexicon raises test CER from `1.7%` to `7.0%`), and "Unseen phrases" contains many out-of-vocabulary / gibberish strings. Real-world accuracy depends strongly on limiting barrel sliding (one light ~8 mm tape band 8 mm below the pen top), turning **Center Stage OFF**, checking samples with `python3 ml/check_sample.py`, and running the independent shape check `python3 ml/letter_test.py` before fine-tuning (`ml/finetune_personal.py`). On flat desks viewed from a single low-angle laptop webcam (~15–20°), vertical strokes heavily foreshorten into depth; tilting the notebook to 45–60° or enabling **+ 2nd Cam (3D)** with an iPhone over USB-C (see [Dual-Camera Stereo 3D Guide](docs/STEREO_3D_PLAN.md)) addresses that geometric limit.

## Project layout

```text
index.html, styles.css   App interface
server.mjs               Local web server and Gemini bridge
js/
  app.js                 Main controller (HW H.264 capture, lens intrinsics, Top-5 word picker, bump recovery)
  cam2-tracker-worker.js Dedicated Cam-2 Web Worker (MediaStreamTrackProcessor + OffscreenCanvas offload)
  pen-pose-tracker.js    Barrel-patch (x, y, angle) pen-top tracker
  direct-hd-tracker.js   Compatibility re-export shim for PenPoseTracker
  line-splitter.js       Post-recording multi-line return-sweep splitter
  vision-engine.js       Fallback tracker
  kinematics.js          Calibration, adaptive 3D rebuild, HMM lifts and sheet rendering
  stereo-engine.js       Dual-camera 3D Stereo calibration, (k1,k2) undistortion, RS de-skew, 11-state IEKF+RTS, online clock-drift & 3-DOF bump recovery
  features-v4.js         19-channel monocular feature extractor (mirrors ml/features_v4.py)
  features-stereo.js     12/18-channel metric Stereo 3D feature extractor (mirrors ml/features_stereo.py)
  neural-recognizer.js   Client for the decoder worker (auto-swaps mono/stereo ONNX + Stereo Deep Read)
  neural-worker.js       Neural models, 450k CSR word bigram + <NUM> + char 5-gram beam search & Tsallis WCN uncertainty
  recognizer.js          Template-matching fallback and Gemini client
  experiment-log.js      Accuracy log for your own tests
  simulator.js           3D rigid-rod finger-pivot demo mode
models/                  Trained v4r & v6-Stereo ONNX models, clean 30k prose lexicon, 450k CSR word bigram LM (`wordlm.bin`) & char 5-gram LM
vendor/ort/              ONNX Runtime Web 1.20.1
vendor/fonts/            Self-hosted IBM Plex Sans & JetBrains Mono variable fonts
ml/                      Data prep, hand-motion sims, training (w/ grad accum), FiLM & session TTA, ONNX export, letter test & checker
docs/                    Technical documentation & Stereo 3D architecture plan
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md): tracking, reconstruction, decoding and server security
- [Machine learning pipeline](docs/ML_PIPELINE.md): data, training, export and personal fine-tuning
- [Optimization notes](docs/OPTIMIZATION_RESEARCH.md): development measurements and planned improvements
- [Dual-Camera Stereo 3D Guide](docs/STEREO_3D_PLAN.md): MacBook + iPhone USB-C metric 3D triangulation & `PenTop v6-Stereo` architecture

## Licensing

**The trained models are for non-commercial use only.** They were trained on datasets whose terms prohibit commercial use (including BRUSH, UNIPEN, and MathWriting 2024):

- `models/pentop-v4-stereo.onnx` (`v6-Stereo`): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (ShareAlike adopted conservatively because MathWriting 2024 is CC BY-NC-SA 4.0).
- `models/pentop-ctc.onnx` (`v4r` mono): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The word list, character LM, fonts, and bundled runtime have their own licences. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full dataset credits and citations.

No licence has been chosen for PenTop's own source code yet.
