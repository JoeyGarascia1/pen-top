# Machine learning pipeline

The scripts in `ml/` prepare datasets, simulate realistic 3D camera + hand physics, train PenTop's local neural CTC models on Apple Silicon MPS (or CPU), and export FP16-storage ONNX weights for the browser.

You don't need any of this to run the app — both trained models are already included: **PenTop v4** (`models/pentop-ctc.onnx`, `9.47 MB`, single-camera 19-ch) and **PenTop v4-Stereo** (`models/pentop-v4-stereo.onnx`, `9.46 MB`, dual-camera metric 3D 12-ch).

## Setup

Python 3.10 or newer:

```bash
pip install torch numpy onnx onnxruntime
```

## Data

| Source | Used for | Size after cleaning | Licence |
| :--- | :--- | :--- | :--- |
| [BRUSH](https://github.com/brownvc/decoupled-style-descriptors) | Real pen strokes from 170 writers (deduplicated) | 23,460 clean training + 3,156 held-out phrases | Non-commercial |
| [PenPal](https://huggingface.co/datasets/breitburg/penpal) | Synthetic everyday English handwriting | 4,920 training + 959 held-out lines | MIT |
| [PluColl](https://zenodo.org/records/7894283) | Real handwritten English words **with recorded in-air (`Z=0`) motion** | 39,475 training (35 writers) + 5,371 val (8 writers) | CC BY 4.0 |
| [FrequencyWords](https://github.com/hermitdave/FrequencyWords) | Lexicon & 5-gram character LM for beam search | 46,693 words + 161 KB 5-gram trie | CC BY-SA 4.0 |
| Your own recordings (optional) | Personal fine-tuning (`ml/data/personal/`) | 20–50 prompted sentences | Private to you |

- BRUSH writers `0–149` are used for training, `150–159` for dev validation, and **`160–169` are sealed for final testing only**.
- PenPal's two held-out handwriting styles are split one to dev and one to sealed test.
- Packed memmap caches (`ml/data/packed/`, `213,125` drawings / `30.5M` points) are built by `ml/loader_v4.py` and stay local (git-ignored).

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

## Model evolution (`v1` → `v4`)

`PenTopV4` in [model_v4.py](../ml/model_v4.py) is a **4.94M-parameter** hybrid `12-Conv + 2-Attention` network (`hidden=288`, 12 masked depthwise-separable Conv+SE blocks with intermediate CTC auxiliary supervision at block 6, followed by 2 multi-head self-attention layers with `4` heads, `dim=224`).

| Version | Architecture | Input | Parameters | ONNX Size | Sealed-Test Mean CER (Unseen) | Everyday English (Unseen Writers) |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| v1 | 10-Conv SE | 8 ch | 1.89M | — | — | — |
| v2 | 12-Conv SE | 8 ch | 3.59M | 6.9 MB | — | — |
| v3 | 12-Conv SE | 11 ch | 3.59M | 6.9 MB | 84.1% planted / 21.7% sliding | 83.7% planted / 22.5% sliding |
| **v4 (mono, included)** | **12-Conv SE + 2-Attention** | **19 ch** | **4.94M** | **9.47 MB** | **6.6%** planted / **6.9%** sliding | **5.1%** CER (`17.1%` WER) |
| **v4-Stereo (3D, included)** | **12-Conv SE + 2-Attention** | **12 ch** | **4.94M** | **9.46 MB** | **4.5%** std / **7.0%** wild (`97.5%` pen F1) | **1.8%** CER (`7.3%` WER) |

*(All rows are apples-to-apples sealed-test evaluations on unseen BRUSH writers `160–169` + held-out PenPal style with the unified 46.7k-word + 5-gram char LM beam search.)*

### 12 metric Stereo 3D input features (`features_stereo.py` / `js/features-stereo.js`)

Computed identically in Python and JavaScript (`max_abs_diff = 2.45e-14`) from triangulated `(x_mm, y_mm, z_mm, z_valid, t_sec)`:

`[dx/H, dy/H, (y-y_med)/H, cos θ, sin θ, cos Δθ, sin Δθ, log_speed, log_dwell, z_mm/H, dz_mm/H, soft_pen_down]`

When a frame uses the 1-camera occlusion fallback (`z_valid = 0`), channels `9–11` cleanly mask to `(0, 0, 0.5)`.

## Train and export (`PenTop v4` & `PenTop v4-Stereo`)

Run from the repository root (BRUSH is ~570 MB; PluColl is ~55 MB from Zenodo):

```bash
# 1. Download & prepare clean deduplicated data + PluColl + packed memmap cache
python3 ml/download_brush.py
python3 ml/download_penpal.py
python3 ml/prepare_v2_data.py
python3 ml/prepare_plucoll.py
python3 ml/loader_v4.py --prepare

# 2. Build unified 46.7k-word lexicon + 5-gram character LM
python3 ml/build_lexicon.py
python3 ml/build_lm.py

# 3. Train PenTop v4 (90 min on 8 GB Apple M1 MPS, capped at 60% Metal VRAM)
python3 ml/train_v4.py \
  --out ml/data/runs_v4/pentop_v4_attn12 \
  --minutes 90 --epoch-samples 20000 --frames 8192 --workers 2 \
  --sim plug_v4 --data plug_v4 --lr 0.0012 --ema 0.9992 --inter 0.3 \
  --model '{"tail":"attn","tail_layers":2,"heads":4,"inter_ctc":6}'

# 4. Export FP16-storage monocular ONNX (9.47 MB, dynamic length masking, parity verified)
python3 ml/export_v4.py --ckpt ml/data/runs_v4/pentop_v4_attn12/best.pt --out models/pentop-ctc.onnx --steps 448

# 5. Train & export PenTop v4-Stereo (60 min warm-started from v4, 12-ch metric 3D nib + height)
python3 ml/train_v4.py \
  --out ml/data/runs_v4/pentop_v4_stereo_attn12 \
  --minutes 60 --epoch-samples 20000 --frames 8192 --workers 2 \
  --sim sim_stereo --data plug_v4 --lr 0.0012 --warmup 0.05 --ema 0.9992 --inter 0.3 --pen 0.3 \
  --model '{"tail":"attn","tail_layers":2,"heads":4,"inter_ctc":6}' \
  --warm ml/checkpoints/pentop_ctc_v4_best.pt
python3 ml/export_v4.py \
  --ckpt ml/data/runs_v4/pentop_v4_stereo_attn12/best.pt \
  --out models/pentop-v4-stereo.onnx --steps 448 --step-ratio 0.16 --version v4-stereo
```

## Personal fine-tuning (Mono & Stereo 3D)

Fine-tuning adapts either `PenTop v4` (single-camera) or `PenTop v4-Stereo` (dual-camera 3D) directly to your exact hand grip, pen, and desk setup in ~2–3 minutes on Apple Silicon MPS:

1. Start the app (`node server.mjs`) and open **Settings → Decoding → Personal Fine-Tuning Deck** (55 built-in prompts).
2. Record 20–50 prompted sentences (single-camera or with **3D Dual-Cam ON**). Metric stereo `(xMm, yMm, zMm, zValid)` and raw camera trajectories are saved to `ml/data/personal/` (git-ignored).
3. Run:

   ```bash
   python3 ml/finetune_personal.py            # auto-detects stereo vs mono samples
   python3 ml/finetune_personal.py --stereo   # explicitly fine-tune 12-ch Stereo 3D model
   python3 ml/finetune_personal.py --mono     # explicitly fine-tune 19-ch Mono model
   ```

The script automatically loads the matching base checkpoint (`pentop_v4_stereo_best.pt` or `pentop_ctc_v4_best.pt`), holds back ~20% of unique prompts for honest validation, freezes BatchNorm statistics, mixes 30% replay to prevent forgetting, guards against regression (backing up `*.base.onnx`), and re-exports the updated ONNX model.
