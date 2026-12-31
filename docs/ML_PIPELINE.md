# Machine learning pipeline

The scripts in `ml/` prepare datasets, simulate realistic 3D camera + hand physics, train PenTop's local neural CTC models on Apple Silicon MPS (or CPU), and export FP16-storage ONNX weights for the browser.

You don't need any of this to run the app — both trained models are already included: **PenTop v4r** (`models/pentop-ctc.onnx`, `9.47 MB`, single-camera 19-ch) and **PenTop v6-Stereo** (`models/pentop-v4-stereo.onnx`, `12.14 MB`, dual-camera metric 3D 18-ch).

## Setup

Python 3.10 or newer:

```bash
pip install torch numpy onnx onnxruntime
```

## Data

| Source | Used for | Size after cleaning | Licence |
| :--- | :--- | :--- | :--- |
| [BRUSH](https://github.com/brownvc/decoupled-style-descriptors) | Real pen strokes from 170 writers (deduplicated; separate lower/upper buckets) | 23,460 train + 3,156 held-out phrases, 62.7k words, 141.9k chars | Non-commercial |
| [PenPal](https://huggingface.co/datasets/breitburg/penpal) | Synthetic everyday English handwriting (streamed Parquet) | 50,000 deduplicated train + 959 held-out lines | MIT |
| [PluColl](https://zenodo.org/records/7894283) | Real handwritten English words **with recorded in-air (`Z=0`) motion** | 39,475 train (35 writers) + 5,371 val (8 writers) | CC BY 4.0 |
| [UNIPEN `train_r01_v07`](https://zenodo.org/records/1195803) | Real cursive/print lines, words & chars **with real `.PEN_UP` in-air strokes** | **804 writers**: 12,351 train lines, 71,020 words, 64,487 chars | Research NC |
| [MathWriting 2024](https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz) | Isolated human digits (`0–9`) & Latin symbols (streamed HTTP) | 2,886 clean train symbols + val split | CC BY-NC-SA 4.0 |
| [UJIpenchars2](https://archive.ics.uci.edu/dataset/177/ujipenchars2) | Isolated online characters (`a–z`, `A–Z`, `0–9`) | **60 writers**: 4,960 train + 2,480 val chars | CC BY 4.0 |
| Prose corpora + [FrequencyWords](https://github.com/hermitdave/FrequencyWords) | Clean 30k prose lexicon, 450k CSR word+EOS bigram LM (`models/wordlm.bin`), and 5-gram char LM (`models/charlm.json`) | **30,000** clean words (`480 KB`) + **450k** Kneser-Ney word+EOS bigrams (`1.73 MB`, `PTWLM002`) + `<NUM>` class (48.5M zero-leakage tokens) | CC BY-SA 3.0/4.0 + PD/NLTK/MIT |
| Your own recordings (optional) | Personal fine-tuning (`ml/data/personal/`) | 50-prompt coverage deck (40 train + 10 sealed eval) | Private to you |

- BRUSH writers `0–149` are used for training, `150–159` for dev validation, and **`160–169` are sealed for final testing only**.
- PenPal's two held-out handwriting styles are split one to dev and one to sealed test.
- Packed memmap caches (`ml/data/packed/`, **469,454 drawings / 98.56M points**) are built by `ml/loader_v4.py` (with `H_px`-scaled kerning, BRUSH `count^-0.5` de-biasing, and 22% Temporal Stitch-CutMix) and stay local (git-ignored).

## Camera & hand physics simulation (`v4`)

[pentop_physics_v4.py](../ml/pentop_physics_v4.py) maps tablet strokes into the **exact 2D browser tracker contract** (matching `js/kinematics.js` line-for-line):

- **Planted-wrist & sliding-wrist hands:** Models stationary-wrist finger-pivoting during words (`ρ = 0.18–0.70`, where the visible pen top moves *opposite* to the nib) with smooth `165 ms` inter-word hand shifts, mixed with hybrid and sliding-wrist writing (`50% planted / 25% hybrid / 25% sliding`).
- **Real & minimum-jerk 3D lifts:** Preserves real recorded in-air trajectories from PluColl (`eos = 2.0`) and synthesizes smooth `1.2–4.5 mm` minimum-jerk 3D lift arcs for BRUSH/PenPal.
- **Propped & flat desks:** Signed camera-to-page angle `φ` covering both propped notebooks (`+22°` to `+68°`) and flat desks (`-12°` to `-40°`, `invertY = true`), pinhole perspective, rolling shutter (`8–28 ms`), exposure blur, `15–60 fps`, barrel-angle dropouts, and `0.65 px / 0.25°` tracker noise.

### 19 live-geometry input features (`features_v4.py` / `js/features-v4.js`)

Computed identically in Python and JavaScript (`max_abs_diff = 1.19e-13`) from raw lever-0 pen-top coordinates and unit 2D barrel direction (no pen-up flag or lever calibration required):

| Index | Feature |
| :--- | :--- |
| 0–1 | Rebuilt nib step `dx/H`, `dy/H` (adaptive planted-wrist rebuild when polarity `corr < -0.35`) |
| 2 | Height relative to line median `(y - y_med)/H` |
| 3–4 | Step direction `(cos θ, sin θ)` |
| 5–6 | Step turn `(cos Δθ, sin Δθ)` |
| 7 | Relative speed `log1p(v / v_med) / 3` |
| 8–10 | Barrel tilt `(ux - ux_med)*4`, `(uy - uy_med)*4`, and angular step `5·Δφ` |
| 11 | Dwell timing `log1p(dt / mean_dt) / 3` |
| 12–13 | Raw pen-top step `dx_top/H`, `dy_top/H` |
| 14–15 | Scaled barrel swing step `(dux·scale)/H`, `(duy·yGain·scale)/H` |
| 16–17 | Line polarity correlation `corr ∈ [-1, 1]` and `log₂(scale/H)/4` |
| 18 | Page pose flag (`1.0` = flat desk / `invertY`, `0.0` = propped notebook) |

## Model evolution (`v1` → `v6-Stereo`, Simulated Benchmarks)

> All figures below are **simulated** (tablet strokes passed through our 3D camera / stereo simulators). Real-world dual-camera footage has not been benchmarked yet.

| Version | Architecture | Input | Params | ONNX Size | Dev CER (unseen) | Sealed-Test CER (unseen) | Unseen Realistic Hand Model (60 lines) |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| v1 | 10-Conv SE | 8 ch | 1.89M | — | — | — | — |
| v2 | 12-Conv SE | 8 ch | 3.59M | 6.9 MB | — | — | — |
| v3 | 12-Conv SE | 11 ch | 3.59M | 6.9 MB | — | 84.1% planted / 21.7% sliding *(legacy lex)* | — |
| v4 (mono) | 12-Conv SE + 2-Attention | 19 ch | 4.94M | 9.47 MB | 14.8% planted | 8.4% planted / 9.5% sliding / 19.3% wild | 37.9% (42.2% w/ drift) |
| **v4r (mono, included)** | **12-Conv SE + 2-Attention (realistic motion)** | **19 ch** | **4.94M** | **9.47 MB** | 32.1% wild | **10.4%** planted / **10.4%** sliding / **22.7%** wild | **29.3%** (32.6% w/ drift) |
| v4-Stereo (3D) | 12-Conv SE + 2-Attention | 12 ch | 4.94M | 9.46 MB | — | 4.5% std / 7.0% wild (`97.5%` pen F1) | — |
| v5-Stereo (3D) | 12-Conv + SC-CTC(4,8) + 3-RoPE-Attn + SwiGLU + LN | 18 ch, T=640 | 6.14M | 12.14 MB | 5.4% std / 9.1% wild | 2.3% std / 4.5% wild (`97.7%` pen F1) | 16.4% (26.1% w/ drift) |
| **v6-Stereo (3D, included, 4h retrain)** | **12-Conv + SC-CTC(4,8) + 3-RoPE-Attn + SwiGLU + LN** | **18 ch, T=640** | **6.14M** | **12.14 MB** | **5.0%** std / **9.2%** wild / **4.9%** stress | **2.3%** std / **4.5%** wild / **2.9%** stress / **15.1%** severe | **7.9%** / **13.4%** w/ drift *(57m)*; **3.7%** `v6-motion` test *(4h)* |

*(Note: `v4r` and `v6-Stereo` retrain `v4` and `v5-Stereo` using `ml/hand_motion.py`, `ml/plug_v4r.py`, and `ml/sim_stereo_v6.py` — adding realistic slower/uneven writing cadence, inter-word reach-back, hand-coupled barrel motion, turning lifts, and slow tracker drift. The extended 4-hour `v6-Stereo` retrain (`218,876` lines, 8 epochs) matches `v5-Stereo` on clean/wild test (`2.3%` / `4.5%`) while beating `v5-Stereo` on Dev Clean (`5.4% → 5.0%`), Stress (`4.3% → 2.9%` test, `8.9% → 4.9%` dev), and Severe Stress (`20.9% → 15.1%` test, `27.2% → 20.2%` dev).)*

### 18 metric Stereo 3D input features (`features_stereo.py` / `js/features-stereo.js`)

Computed identically in Python and JavaScript (`max_abs_diff = 1.47e-14`) from triangulated `(x_mm, y_mm, z_mm, d_page, miss_mm, z_valid, t_sec)`:

`[dx/H, dy/H, (y-y_med)/H, cos θ, sin θ, cos Δθ, sin Δθ, log_speed, log_dwell, z_mm/H, dz_mm/H, soft_pen_down, 4*(dx_p - med), 4*(dy_p - med), 4*(dz_p - med), 10*ddx_p, 10*ddy_p, z_valid*exp(-miss_mm/2)]`

When a frame uses the 1-camera occlusion fallback (`z_valid = 0`), channels `9–11` mask to `(0, 0, 0.5)` and channel `17` masks to `0.0`.

## Train and export (`PenTop v4r` & `PenTop v6-Stereo`)

Run from the repository root:

```bash
# 1. Download & prepare all 6 datasets + packed memmap cache (469k drawings / 98.6M points)
python3 ml/download_brush.py
python3 ml/download_penpal.py
python3 ml/download_unipen.py
python3 ml/download_mathwriting.py
python3 ml/download_ujipenchars2.py
python3 ml/prepare_v2_data.py
python3 ml/prepare_plucoll.py
python3 ml/loader_v4.py --prepare

# 2. Build clean 30k prose lexicon, 450k CSR word+EOS bigram LM & prose 5-gram char LM (strictly excluding eval text)
python3 ml/build_lexicon.py
python3 ml/build_wordlm.py
python3 ml/build_lm.py --prose
python3 ml/tune_stereo_decoder.py --sim sim_stereo_v6 && python3 ml/tune_stereo_decoder.py --mono

# 3. Retrain PenTop v6-Stereo & v4r on realistic hand motion (checkpointed every 3 min, writes to models/candidates/)
#    On 8 GB Apple Silicon M1, --accum 2 --min-batch 2 unlocks CR-CTC (--cr 0.2) + strong masking (--mask-share 0.35) inside ~1.1-2.8 GB Metal RAM!
bash ml/retrain_real_motion.sh both
# Example 8 GB M1 CR-CTC run (architecture is read automatically from --warm checkpoint):
# python3 ml/train_v4.py --sim sim_stereo_v6 --warm ml/checkpoints/pentop_v5_stereo_best.pt --frames 1792 --accum 2 --min-batch 2 --cr 0.2 --mask-share 0.35 --minutes 240
```

## Recording checks, letter test & personal fine-tuning (Mono & Stereo 3D)

Fine-tuning adapts either `PenTop v4r` (single-camera) or `PenTop v6-Stereo` (dual-camera 3D) directly to your exact hand grip, pen, and desk setup in ~2–9 minutes on Apple Silicon MPS:

1. Start the app (`node server.mjs`), optionally toggle the non-modal **Filming Deck** HUD strip in the top bar (or open **Settings → Decoding → Personal Fine-Tuning Deck**), and use **`Space`** to step through the 4-step 3D calibration hands-free:
   - **Sentences (50):** Prompts 1–20 alternate Train / Sealed Eval (covering all `a–z`, `0–9`, contractions, and 5 out-of-lexicon names); record at least 30 lines (20 train + 10 sealed eval) and optionally 5–10 lines on a **second day** for cross-day evaluation.
   - **Letter sheet (25 rows):** `a–z` × 10 and `0–9` × 5 (`set: "letters"`), automatically skipped during sentence tuning and used for the independent shape test below.
2. After Line 1 (and after all lines), verify capture health, optionally retrack/calibrate intrinsics/apply unsupervised session TTA, run the independent geometric letter test, and score baseline accuracy with session-grouped confidence intervals:

   ```bash
   python3 ml/check_sample.py                  # verify newest sample (clips, clocks, calibration, tracking slip; accepts files or folders)
   python3 ml/check_sample.py --all            # verify all saved samples
   python3 ml/board_focal.py cam1.webm cam2.webm [--k2] # optional: measure true (f, cx, cy, k1, k2) JSON to paste into Settings or --intrinsics
   node ml/retrack.mjs --all --intrinsics cam.json # optional: redo saved lines from films -> ml/data/personal-retracked
   python3 ml/letter_test.py --mode both       # independent 1-NN DTW shape test (separates tracking vs. reader errors!)
   python3 ml/session_tta.py ml/data/personal --out-params tta.json --apply-out ml/data/personal-tta # optional: unsupervised 5-param per-session TTA
   node ml/score_samples.mjs --json base.json  # score 1-cam, 2-cam & combined (session-grouped CIs)
   ```

3. Fine-tune (pass `--data-dir ml/data/personal-retracked` or `ml/data/personal-tta` to train on retracked/TTA folders; second-day recordings are held out strictly even under `--refit-all` / `--folds`; use `--adapter film` or `film+stem` for low-shot 10–25 line sessions with zero-overhead algebraic folding into `ChannelLayerNorm`):

   ```bash
   python3 ml/finetune_personal.py --stereo --score-only
   python3 ml/finetune_personal.py --stereo --adapter film --folds 5 --holdout-day latest   # low-shot 25.6k-param FiLM (folds into base ONNX)
   python3 ml/finetune_personal.py --stereo --data-dir ml/data/personal-tta --adapter film --folds 5 --holdout-day latest
   python3 ml/finetune_personal.py --stereo --folds 5 --holdout-day latest                  # full-model discriminative-LR tuning
   python3 ml/finetune_personal.py --mono --folds 5 --holdout-day latest
   node ml/score_samples.mjs --compare base.json  # exact paired diff on the same lines & sessions!
   ```

The script loads `ml/checkpoints/pentop_v5_stereo_best.pt` (holding `v6-Stereo` weights) or `pentop_ctc_v4_best.pt` (`v4r`), skips letter-sheet rows and slipped (`offTrack`) takes automatically, uses realistic hand-motion replay (`sim_stereo_v6` / `plug_v4r`), discriminative LRs + L2-SP anchor + EMA (`0.992`), dual-gate validation (`>= 90%` paired resampling probability of improvement AND general dev regression `<= +1.5%` CER), preserves tuned decoder settings on export, and backs up `*.base.onnx` / `*.base-meta.json`.
