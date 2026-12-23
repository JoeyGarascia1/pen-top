# Machine learning pipeline

The scripts in `ml/` download data, simulate the camera, train the model and export it for the browser. They were developed on an Apple M1 and fall back to the CPU when Metal isn't available.

You don't need any of this to run the app. The trained model is already in `models/`.

## Setup

Python 3.10 or newer:

```bash
pip install torch numpy onnx onnxruntime
```

## Data

| Source | Used for | Size after cleaning | Licence |
| :--- | :--- | :--- | :--- |
| [BRUSH](https://github.com/brownvc/decoupled-style-descriptors) | Real pen strokes from 170 writers | 29,183 training and 3,156 held-out phrases | Non-commercial |
| [PenPal](https://huggingface.co/datasets/breitburg/penpal) | Synthetic handwriting of everyday English | 4,920 training and 959 held-out lines | MIT |
| [FrequencyWords](https://github.com/hermitdave/FrequencyWords) | Word list for the beam search | 46,693 words | CC BY-SA 4.0 |
| Your own recordings (optional) | Personal fine-tuning | Whatever you record | Private to you |

BRUSH writers 0–149 are used for training and 150–169 are held out. PenPal has 13 handwriting styles, two of them held out.

Two things to know when reproducing the training:

- The original runs also used `ml/data/english_sentences.txt`, a plain-text file of English sentences. No script downloads it. Training works without it, but results will differ.
- `download_datasets.py` also fetches the UJI Pen Characters set, which the current models don't use.

## Camera simulation

Datasets record the nib on a tablet, but PenTop sees the top of the pen through a webcam. [pentop_physics_v3.py](../ml/pentop_physics_v3.py) converts one into the other, choosing random settings for each training sample:

- **Pen lifts:** smooth arcs with a base height of 1.2–4.5 mm, so the model learns from continuous motion.
- **Hand movement:** a mix of arm movement and finger bending. The fingers pivot 28–46 mm above the nib and the pen top sits 125–160 mm above it.
- **Camera:** raised 22–68° with up to 9° of roll.
- **Tracking errors:** angle noise, 24–55 fps, timing jitter, short dropouts and lever-length errors from 0× to 1.55×.

### Input features

Python and JavaScript compute the same 11 values for each step. `H` is the line height.

| Index | Feature |
| :--- | :--- |
| 0–1 | Horizontal and vertical step, divided by `H` |
| 2 | Height relative to the middle of the line, divided by `H` |
| 3–4 | Direction, as cosine and sine |
| 5–6 | Change of direction, as cosine and sine |
| 7 | Relative speed, on a log scale |
| 8–9 | Barrel tilt relative to the line's median tilt |
| 10 | Change in barrel angle |

## Model

`PenTopCTCNet` in [model.py](../ml/model.py) is a one-dimensional convolutional network with squeeze-and-excitation blocks and 3.59M parameters. It has two outputs: character probabilities, trained with CTC loss, and a pen-down probability.

| Version | Input | Parameters | CER / WER on new writers and new phrases |
| :--- | :--- | ---: | ---: |
| v1 | 8 features | 1.89M | 15.3% / 48.7% |
| v2 | 8 features | 3.59M | 15.1% / 50.2% |
| v3 (included) | 11 features | 3.59M | 15.6% / 51.9% |

Version 3 doesn't read new phrases better than the earlier versions. Its gain is in handling a wrong lever length: at 0.4× the true length, its greedy CER fell from 51.0% after the first training epoch to 26.3% after the last. The v1 and v2 figures come from their training summaries in `ml/checkpoints/`. The v3 figures were measured on the exported model.

### How to read the test results

Of the 3,156 held-out BRUSH phrases, 2,987 have text that also appears in the training set, written by other people. Scores over the whole set therefore look far better than scores on the 169 phrases with new text. Quote the second number when describing how well PenTop reads something new.

Every test uses simulated camera data, not real webcam recordings.

## Train and export

Run these from the repository root. BRUSH is a download of about 570 MB.

```bash
# Download data
python3 ml/download_datasets.py
python3 ml/download_brush.py
python3 ml/download_penpal.py

# Build the word list, word pairs and training cache
python3 ml/build_lexicon.py
python3 ml/build_bigrams.py
python3 ml/prepare_v2_data.py

# Train v2, then continue to v3
python3 ml/train_v2.py --epochs 26 --epoch-size 30000 --batch-size 48 --hidden 288 --blocks 12
python3 ml/train_v3.py --epochs 10 --epoch-size 26000 --batch-size 48 --lr 9.0e-4

# Export to models/pentop-ctc.onnx
python3 ml/export_onnx.py
```

On an M1, the ten v3 epochs took about 65 minutes.

The export stores weights as 16-bit floats and converts them back to 32-bit when the model loads. This halves the file size, and the export script checks the result against the original model.

### Older scripts

- `prepare_brush.py` and `train.py` build and train v1.
- `diagnose_v2.py` analyses the 8-feature v2 model. It does not run against the included v3 model.

## Personal fine-tuning

Fine-tuning adapts the model to your pen, grip and camera. It starts from a PyTorch checkpoint in `ml/checkpoints/`. Checkpoints aren't included in this repository, so you need to train the model first.

1. Start the app and open **Settings → Decoding → Personal Fine-Tuning Deck**.
2. Record 20–50 of the prompted sentences. They are saved to `ml/data/personal/`, which git ignores.
3. Run:

   ```bash
   python3 ml/finetune_personal.py
   ```

The script holds back about 20% of your recordings to measure the change, mixes in BRUSH samples if the training cache exists, and replaces `models/pentop-ctc.onnx`. Keep a copy of the original if you might want it back.
