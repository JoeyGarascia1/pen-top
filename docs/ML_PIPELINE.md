# Machine learning pipeline

The scripts in `ml/` prepare datasets, simulate realistic 3D camera + hand physics, train PenTop's local neural CTC models on Apple Silicon MPS (or CPU), and export FP16-storage ONNX weights for the browser.

You don't need any of this to run the app — both trained models are already included: **PenTop v4** (`models/pentop-ctc.onnx`, `9.47 MB`, single-camera 19-ch) and **PenTop v5-Stereo** (`models/pentop-v4-stereo.onnx`, `12.14 MB`, dual-camera metric 3D 18-ch).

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
| [FrequencyWords](https://github.com/hermitdave/FrequencyWords) | Scrubbed lexicon & 5-gram character LM for beam search | **35,072** clean words (`11.6k` OCR tokens purged) + 161 KB 5-gram trie | CC BY-SA 4.0 |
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

## Model evolution (`v1` → `v5-Stereo`, Simulated Benchmarks)

> All figures below are **simulated** (tablet strokes passed through our 3D camera / stereo simulators). Real-world dual-camera footage has not been benchmarked yet.

| Version | Architecture | Input | Params | ONNX Size | Dev CER (unseen) | Sealed-Test CER (unseen) |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| v1 | 10-Conv SE | 8 ch | 1.89M | — | — | — |
| v2 | 12-Conv SE | 8 ch | 3.59M | 6.9 MB | — | — |
| v3 | 12-Conv SE | 11 ch | 3.59M | 6.9 MB | — | 84.1% planted / 21.7% sliding *(legacy lex)* |
| **v4 (mono, included)** | **12-Conv SE + 2-Attention** | **19 ch** | **4.94M** | **9.47 MB** | 14.8% planted | **8.4%** planted / **9.5%** sliding / **19.3%** wild *(current 35.1k lex)* |
| v4-Stereo (3D) | 12-Conv SE + 2-Attention | 12 ch | 4.94M | 9.46 MB | — | 4.5% std / 7.0% wild (`97.5%` pen F1) |
| **v5-Stereo (3D, included)** | **12-Conv + SC-CTC(4,8) + 3-RoPE-Attn + SwiGLU + LN** | **18 ch, T=640** | **6.14M** | **12.14 MB** | **5.4%** std / **9.1%** wild | **2.3%** std / **4.5%** wild (`97.7%` pen F1) |

*(Note: `v4` was trained on BRUSH + PenPal + PluColl prior to the `v5-Stereo` 469k data expansion; `v5-Stereo` is evaluated through the true 2-camera forward-projection simulator `ml/sim_stereo_v5.py` with `Lu` error, rolling-shutter barrel shear, bursty hand-shortened angle noise, and 1-cam occlusions. Under stricter simulated stress — still hand + calibration offsets + tracking dropouts + 2× noise — `v5-Stereo` reaches `27.2%` dev / `20.9%` test CER.)*

### 18 metric Stereo 3D input features (`features_stereo.py` / `js/features-stereo.js`)

Computed identically in Python and JavaScript (`max_abs_diff = 1.47e-14`) from triangulated `(x_mm, y_mm, z_mm, d_page, miss_mm, z_valid, t_sec)`:

`[dx/H, dy/H, (y-y_med)/H, cos θ, sin θ, cos Δθ, sin Δθ, log_speed, log_dwell, z_mm/H, dz_mm/H, soft_pen_down, 4*(dx_p - med), 4*(dy_p - med), 4*(dz_p - med), 10*ddx_p, 10*ddy_p, z_valid*exp(-miss_mm/2)]`

When a frame uses the 1-camera occlusion fallback (`z_valid = 0`), channels `9–11` mask to `(0, 0, 0.5)` and channel `17` masks to `0.0`.

## Train and export (`PenTop v4` & `PenTop v5-Stereo`)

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

# 2. Build scrubbed 35.1k-word lexicon + 5-gram character LM
python3 ml/build_lexicon.py
python3 ml/build_lm.py

# 3. Train, export & dev-tune PenTop v5-Stereo in one command (180 min on 8 GB Apple Silicon MPS)
MINUTES=180 bash ml/train_v5_stereo.sh
```

## Personal fine-tuning (Mono & Stereo 3D)

Fine-tuning adapts either `PenTop v4` (single-camera) or `PenTop v5-Stereo` (dual-camera 3D) directly to your exact hand grip, pen, and desk setup in ~2–4 minutes on Apple Silicon MPS:

1. Start the app (`node server.mjs`) and open **Settings → Decoding → Personal Fine-Tuning Deck** (50 curated coverage prompts: 40 Train + 10 Sealed Eval covering all `a–z`, `0–9`, contractions, double letters, and confusion pairs).
2. Record 40–50 prompted sentences (single-camera or with **3D Dual-Cam ON**). Metric stereo `(xMm, yMm, zMm, dxPage, dyPage, dzPage, missMm, zValid)` and raw camera trajectories are saved to `ml/data/personal/` (git-ignored).
3. Run:

   ```bash
   python3 ml/finetune_personal.py              # auto-detects stereo vs mono samples
   python3 ml/finetune_personal.py --stereo     # explicitly fine-tune Stereo 3D model
   python3 ml/finetune_personal.py --stereo --refit-all  # final refit on all 50 clips after validation
   ```

The script loads `ml/checkpoints/pentop_v5_stereo_best.pt` (or `pentop_v4_stereo_best.pt` / `pentop_ctc_v4_best.pt`), uses **CTC forced-aligned personal word slicing & sentence remixing** (`25%` full clips + `25%` remixed personal words + `50%` full multi-writer `loader_v4` replay), discriminative LRs + L2-SP anchor + EMA (`0.992`), dual-gate validation (must improve your 10 sealed eval prompts AND regress base dev `< +1.5%`), backs up `*.base.onnx`, and auto-exports the updated ONNX model.
