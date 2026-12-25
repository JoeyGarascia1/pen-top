# Third-party notices

## Trained models: `models/pentop-ctc.onnx`, `models/pentop-v4-stereo.onnx`

Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) / [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use only).

The models were trained in part on the BRUSH dataset (and for v5-Stereo, UNIPEN `train_r01_v07` and MathWriting 2024). Their terms allow models trained on them to be shared only under terms that prohibit commercial use. The same restriction applies to any model you fine-tune from these checkpoints.

### BRUSH dataset

From [Generating Handwriting via Decoupled Style Descriptors](https://github.com/brownvc/decoupled-style-descriptors), Brown University. The dataset itself is not included in this repository.

```bibtex
@inproceedings{kotani2020generating,
  title={Generating Handwriting via Decoupled Style Descriptors},
  author={Kotani, Atsunobu and Tellex, Stefanie and Tompkin, James},
  booktitle={European Conference on Computer Vision},
  pages={764--780},
  year={2020},
  organization={Springer}
}
```

### PenPal dataset

[breitburg/penpal](https://huggingface.co/datasets/breitburg/penpal), MIT licence. This is synthetic handwriting. The dataset itself is not included in this repository.

### PluColl dataset

[PluColl Online Handwriting Dataset](https://zenodo.org/records/7894283) (`Plucoll-hwr-lbl.tgz`), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Real handwritten English word recordings including in-air (`Z=0`) pen trajectories. The dataset itself is not included in this repository.

### UNIPEN `train_r01_v07` dataset

[UNIPEN `train_r01_v07`](https://zenodo.org/records/1195803) (International Unipen Foundation, research / non-commercial use). Online handwritten characters, words, and sentences including recorded `.PEN_UP` in-air trajectories. The dataset itself is not included in this repository.

### MathWriting 2024 dataset

[MathWriting](https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz) (Google Research, 2024), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Used for isolated human-written digits (`0–9`) and Latin symbols. The dataset itself is not included in this repository.

### UJIpenchars2 dataset

[UJIpenchars2](https://archive.ics.uci.edu/dataset/177/ujipenchars2) (UCI Machine Learning Repository), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Isolated online handwritten characters from 60 writers. The dataset itself is not included in this repository.

## Word list and character language model: `models/lexicon-50k.json`, `models/charlm.json`

Derived from the 2018 English list in [FrequencyWords](https://github.com/hermitdave/FrequencyWords) by Hermit Dave, which is based on OpenSubtitles (`lexicon-50k.json`, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). `models/charlm.json` is a compact 5-gram character backoff model built by `ml/build_lm.py`.

## Self-hosted typography: `vendor/fonts/`

- **IBM Plex Sans** (variable `.woff2`): Copyright © IBM Corp., [SIL Open Font License 1.1](https://scripts.sil.org/OFL).
- **JetBrains Mono** (variable `.woff2`): Copyright © JetBrains s.r.o., [SIL Open Font License 1.1](https://scripts.sil.org/OFL).

## Word pairs: `models/bigrams.json`

Scores for common English word pairs, computed by `ml/build_bigrams.py` from PenPal training text, a set of English sentences that the script attributes to the IAM corpus, and a short hand-written list. Pairs are limited to words in the word list above. The source sentences are not included in this repository.

## ONNX Runtime Web 1.20.1: `vendor/ort/`

Copyright (c) Microsoft Corporation. MIT licence, see [vendor/ort/LICENSE](vendor/ort/LICENSE). The files are unmodified copies from the `onnxruntime-web` npm package.
