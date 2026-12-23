# Architecture

PenTop reconstructs handwriting from the motion of a pen's cap and upper barrel.

```mermaid
flowchart LR
    Cam["Webcam or saved clip"] --> Track["Pen tracker<br/>uses pixels above the horizon only"]
    Track -->|"tip position, barrel angle, time"| Kin["Reconstruction<br/>smoothing, calibration,<br/>pen lifts, line breaks"]
    Kin -->|"pen trajectory"| Worker["Web Worker<br/>ONNX model and beam search"]
    Worker --> Local["Local transcript"]
    Kin -->|"rendered passage image"| Server["Local server<br/>agy command-line tool"]
    Server --> Gemini["Gemini transcript"]
```

## The horizon line

The user drags a horizontal line across the camera view, and the paper sits below it. Tracking uses only what is above the line.

- **Main tracker** ([direct-hd-tracker.js](../js/direct-hd-tracker.js)): the crop taken from each video frame is cut off at the line before any pixels are read.
- **Fallback tracker** ([vision-engine.js](../js/vision-engine.js)): a small copy of the whole frame is made, but every tracking loop stops at the line.

The line limits tracking, not recording. The live preview shows the full camera picture and saved clips contain it.

## Tracking

- **Pen top:** a 15×15 Gaussian-weighted template is matched with zero-mean normalized cross-correlation. A brightness check stops it drifting onto clothing or background clutter.
- **Barrel angle:** the tracker samples both edges of the barrel and fits lines with RANSAC. If the fit fails, the sample is marked `angleValid: false` and filled in later by interpolation.
- **Timing:** `requestVideoFrameCallback` supplies the capture time of each frame, so display refresh jitter doesn't distort pen speed.

## Reconstruction

[kinematics.js](../js/kinematics.js) turns tracked points into lines of writing.

1. **Smoothing.** Tip position and barrel angle go through the same zero-phase Gaussian filter (σ = 0.55 frames), which adds no lag between them.
2. **Projection.** The pen top doesn't move exactly like the nib. When the fingers bend, the top swings the opposite way. PenTop projects along the barrel by a *lever length* to estimate the nib position.
3. **Pen lifts.** A two-state hidden Markov model labels each stretch of motion as pen down or pen up.
4. **Line breaks.** A new line starts when the pen moves far enough left and down across several frames.

### Calibration

Four short strokes, made anywhere on the hidden paper, set the geometry:

| Stroke | What it gives |
| :--- | :--- |
| Horizontal, moving the arm | Camera direction for "across" |
| Vertical, moving the arm | Camera direction for "down". Together these two correct mirroring, roll, skew and foreshortening |
| Small circles with the wrist planted | Lever length |
| Lift and tap | How far the pen top moves when the pen leaves the paper |

## Decoding

### Local reader

[neural-worker.js](../js/neural-worker.js) runs in a Web Worker so the interface stays responsive.

1. Each line is resampled into evenly spaced steps with 11 features per step. The [pipeline guide](ML_PIPELINE.md#input-features) lists them.
2. The features are padded to 288 steps, to match training, and passed to a 3.59M-parameter convolutional network. The model file is 6.9 MB.
3. A CTC beam search combines the network's output with a 46,693-word list and 10,438 word pairs.

When the lever length is uncertain, the worker tries several values on the longest line, including zero, and keeps the one the model is most confident about.

If the model can't load, [recognizer.js](../js/recognizer.js) falls back to simple letter template matching.

### Gemini reader

The reconstructed passage is rendered as a PNG and posted to the local server, which passes it to the `agy` command-line tool. `agy` sends the image to Google. If `agy` isn't installed, the app turns this option off and uses the local reader. Replies that don't match the expected JSON format are rejected.

## Server security

[server.mjs](../server.mjs) is meant for use on your own computer only.

- It listens on `127.0.0.1` and checks the `Host` header, which blocks DNS rebinding.
- API requests need an `X-PenTop-Client: 1` header and a same-origin request, so other websites can't call them. Cross-origin preflight requests are refused.
- `agy` runs in plan mode with its sandbox on, and is stopped after 90 seconds.
- Static files come from an allowlist: the interface, `js/`, `models/`, `vendor/ort/` and `clips/`. The `captures/` and `ml/` folders are never served.
