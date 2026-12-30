# Third-party notices

## Trained models

- **`models/pentop-v4-stereo.onnx` (`PenTop v6-Stereo`):** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial, ShareAlike — adopted conservatively because MathWriting 2024 is CC BY-NC-SA 4.0).
- **`models/pentop-ctc.onnx` (`PenTop v4r` single-camera):** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use only).

Both models were trained in part on datasets whose terms prohibit commercial use. The same non-commercial (and, for `v5-Stereo`, ShareAlike) restriction applies to any model fine-tuned from these checkpoints. None of the upstream datasets are redistributed in this repository.

### BRUSH dataset

From [Generating Handwriting via Decoupled Style Descriptors](https://github.com/brownvc/decoupled-style-descriptors), Brown University (non-commercial terms).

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

[breitburg/penpal](https://huggingface.co/datasets/breitburg/penpal), MIT licence. Synthetic handwriting trajectories (generated upstream using [sjvasquez/handwriting-synthesis](https://github.com/sjvasquez/handwriting-synthesis), which has no stated repository licence).

### PluColl dataset

Lambert Schomaker, University of Nijmegen — [PluColl Online Handwriting Dataset](https://zenodo.org/records/7894283) (`Plucoll-hwr-lbl.tgz`, Zenodo record 7894283), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Real handwritten English word recordings including in-air (`Z=0`) pen trajectories.

### UNIPEN `train_r01_v07` dataset

International Unipen Foundation — [Unipen data set of on-line (vectorial) handwriting - train_r01_v07](https://zenodo.org/records/1195803) (DOI: `10.5281/zenodo.1195803`; research / non-commercial distribution terms per upstream README). Online handwritten characters, words, and sentences including recorded `.PEN_UP` in-air trajectories.

```bibtex
@inproceedings{guyon1994unipen,
  title={UNIPEN project of on-line data exchange and recognizer benchmarks},
  author={Guyon, Isabelle and Schomaker, Lambert and Plamondon, R{\'e}jean and Liberman, Mark and Janet, Stan},
  booktitle={Proceedings of the 12th International Conference on Pattern Recognition (ICPR)},
  pages={29--33},
  year={1994}
}
```

### MathWriting 2024 dataset

Philippe Gervais, Anastasiia Fadeeva, and Andrii Maksai (Google Research) — [MathWriting: A Dataset For Handwritten Mathematical Expression Recognition](https://arxiv.org/abs/2404.10690) ([dataset](https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz), [code](https://github.com/google-research/google-research/tree/master/mathwriting)), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Used for isolated human-written digits (`0–9`) and Latin symbols in `v5-Stereo`.

### UJIpenchars2 dataset

Federico Prat, María José Castro, David Llorens, Andrés Marzal, and Juan Miguel Vilar (Universitat Jaume I / Universitat Politècnica de València) — [UJI Pen Characters (Version 2)](https://archive.ics.uci.edu/dataset/177/ujipenchars2) (UCI Machine Learning Repository), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Isolated online handwritten characters from 60 writers.

```bibtex
@inproceedings{llorens2008ujipenchars,
  title={The UJIpenchars Database: a Pen-Based Database of Isolated Handwritten Characters},
  author={Llorens, David and Prat, Federico and Marzal, Andr{\'e}s and Vilar, Juan Miguel and Castro, Mar{\'\i}a Jos{\'e} and Amengual, Juan Carlos and Barrachina, Sergio and Castellanos, Antonio and Espa{\~n}a, Salvador and G{\'o}mez, Jon Ander and Gorbe, Jorge and Gordo, Albert and Palaz{\'o}n, Vicente and Peris, Gema and Ramos-Garijo, Rafael and Zamora, Francisco},
  booktitle={Proceedings of LREC 2008},
  year={2008}
}
```

### IAM sentence prompt text

A local sentence list attributed to the [IAM On-Line Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) (non-commercial research terms) is used optionally by `ml/loader_v4.py` (~10% of stitched synthetic training prompts). The text file itself is not included in this repository.

## Word list, word bigram LM, and character language model: `models/lexicon-50k.json`, `models/wordlm.bin`, `models/charlm.json`

- **`models/lexicon-50k.json`:** Clean 30,000-word written-English prose frequency lexicon built by `ml/build_lexicon.py` blending the public written-English corpora below (78%) with the scrubbed 2018 English list in [FrequencyWords](https://github.com/hermitdave/FrequencyWords) by Hermit Dave (based on OpenSubtitles, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), 22%), with all held-out evaluation lines and 4-word runs strictly excluded.
- **`models/wordlm.bin`:** Compact `1.73 MB` binary CSR Modified Kneser-Ney word bigram + `</s>` EOS language model (`PTWLM002`, `450,000` pruned bigrams + `<NUM>` digit class) built by `ml/build_wordlm.py` over ~48.5M zero-leakage written-English tokens from:
  - **WikiText-103** (`Salesforce/wikitext`, train shard 0) — [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
  - **Project Gutenberg**, **US Presidential Inaugural Addresses**, and **US State of the Union Addresses** (via NLTK) — Public Domain
  - **Brown Corpus** (Brown University) and **Reuters-21578** (via NLTK) — Academic / Non-commercial research terms
  - **ABC News 2006** and **NLTK WebText** (via NLTK) — NLTK corpus distribution
  - **PenPal training split** (`breitburg/penpal`, train only) — MIT licence
- **`models/charlm.json`:** Compact 5-gram Witten-Bell character backoff model (`515 KB`, `214,358` entries) built by `ml/build_lm.py --prose` over the same zero-leakage written-English prose corpora above.

## Self-hosted typography: `vendor/fonts/`

- **IBM Plex Sans** (variable `.woff2`): Copyright © IBM Corp., [SIL Open Font License 1.1](https://scripts.sil.org/OFL).
- **JetBrains Mono** (variable `.woff2`): Copyright © JetBrains s.r.o., [SIL Open Font License 1.1](https://scripts.sil.org/OFL).

## ONNX Runtime Web 1.20.1: `vendor/ort/`

Copyright (c) Microsoft Corporation. MIT licence, see [vendor/ort/LICENSE](vendor/ort/LICENSE). The files are unmodified copies from the `onnxruntime-web` npm package.
