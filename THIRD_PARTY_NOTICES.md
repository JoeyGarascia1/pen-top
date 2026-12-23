# Third-party notices

## Trained model: `models/pentop-ctc.onnx`

Licence: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use only).

The model was trained in part on the BRUSH dataset. BRUSH's terms allow models trained on it to be shared only under terms that prohibit commercial use. The same restriction applies to any model you fine-tune from this one.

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

## Word list: `models/lexicon-50k.json`

Derived from the 2018 English list in [FrequencyWords](https://github.com/hermitdave/FrequencyWords) by Hermit Dave, which is based on OpenSubtitles. The words were filtered and their counts converted to log-probabilities.

Licence: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Word pairs: `models/bigrams.json`

Scores for common English word pairs, computed by `ml/build_bigrams.py` from PenPal training text, a set of English sentences that the script attributes to the IAM corpus, and a short hand-written list. Pairs are limited to words in the word list above. The source sentences are not included in this repository.

## ONNX Runtime Web 1.20.1: `vendor/ort/`

Copyright (c) Microsoft Corporation. MIT licence, see [vendor/ort/LICENSE](vendor/ort/LICENSE). The files are unmodified copies from the `onnxruntime-web` npm package.
