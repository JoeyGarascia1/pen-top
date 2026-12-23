# PenTop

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

To try it without a camera, switch the input to **Demo** and press **Write Blind Demo**. The passage is read automatically at the end, using Gemini unless you have turned it off. The local reader gets the two-line sample right, but makes some mistakes on the three-line one.

To use your own pen:

1. Choose **Webcam** and start the camera.
2. Drag the horizon line down to the top edge of your notebook, so the paper sits below it.
3. Click the top of your pen to lock the tracker onto it.
4. Open **Settings → Camera → Calibrate Writing** and make the four short strokes it asks for. This step is optional but recommended.
5. Press **Record** (or `R`), write, then press **Stop**.
6. Click **Read with Neon**. To stay offline, first turn off **Use Gemini 4 Neon when reading** in **Settings → Decoding**.

A 60 fps camera and a notebook tilted 45–60° give the best tracking.

## Privacy

- The server listens only on `127.0.0.1`.
- With the local reader, nothing leaves your computer.
- **The Gemini reader is on by default.** It sends an image of the reconstructed pen strokes, not camera video, to Google through a signed-in `agy` command-line tool. Without `agy`, use the local reader.
- Saved clips contain the full camera picture, including anything below the horizon line. Clips, captures and personal training samples stay on your computer and are ignored by git.

## Accuracy

These are results for the model in this repository, using the same beam-search settings as the app. CER and WER are character and word error rates, so lower is better.

| Test set | Samples | CER | WER |
| :--- | ---: | ---: | ---: |
| New writers, phrases not in the training text | 169 | 15.6% | 51.9% |
| New writers, phrases that also appear in the training text | 300 | 1.9% | 10.0% |
| Everyday English assembled from new writers' letters | 240 | 13.2% | 38.8% |
| PenPal synthetic handwriting, styles not used in training | 240 | 3.5% | 12.3% |
| No lever correction, using raw pen-top motion | 200 | 28.2% | 80.5% |

The first row is the fairest measure of reading something new: about half the words contain a mistake. The second row is much better because the model has seen those phrases before.

All of these tests use recorded or synthetic pen strokes passed through a simulated camera. Accuracy with a real webcam has not been measured systematically.

## Project layout

```text
index.html, styles.css   App interface
server.mjs               Local web server and Gemini bridge
js/
  app.js                 Main controller
  direct-hd-tracker.js   Pen-top and barrel-angle tracking
  vision-engine.js       Fallback tracker
  kinematics.js          Smoothing, calibration, pen lifts and line breaks
  neural-recognizer.js   Client for the decoder worker
  neural-worker.js       Neural model and beam search, in a Web Worker
  recognizer.js          Template-matching fallback and Gemini client
  experiment-log.js      Accuracy log for your own tests
  simulator.js           Demo mode
models/                  Trained model, word list and word pairs
vendor/ort/              ONNX Runtime Web 1.20.1
ml/                      Training, export and fine-tuning scripts
docs/                    Technical documentation
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md): tracking, reconstruction, decoding and server security
- [Machine learning pipeline](docs/ML_PIPELINE.md): data, training, export and personal fine-tuning
- [Optimization notes](docs/OPTIMIZATION_RESEARCH.md): development measurements and planned improvements

## Licensing

**The trained model is for non-commercial use only.** It was trained on the BRUSH dataset, whose terms require this. `models/pentop-ctc.onnx` is shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The word list and the bundled runtime have their own licences. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details and dataset credits.

No licence has been chosen for PenTop's own source code yet.
