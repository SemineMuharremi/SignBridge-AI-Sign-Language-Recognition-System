# SignBridge AI — Architecture

Status: Phase 0 design. Nothing described here is implemented yet; this
document defines the target structure for subsequent phases and will be
revised as real constraints are discovered during implementation.

## 1. Design goals

- Separate camera I/O, hand detection, preprocessing, inference, and text
  construction into independently testable components.
- Allow a new recognition model (e.g. a word-level model in a later phase)
  to be added without rewriting the capture pipeline, the UI, or existing
  models.
- Keep the inference path pure C#/.NET + ONNX Runtime — no Python process
  dependency at runtime. Python is a training-time tool only.
- Avoid speculative abstraction: build only the seams actually needed for
  the alphabet-recognition milestone first; generalize when a second model
  type (temporal) is added, not before.

## 2. Component responsibilities

1. **Desktop Presentation Layer (WPF)**
   Displays the live camera feed, overlays detected hand landmarks,
   displays recognized letters/words and the constructed text buffer,
   and surfaces confidence/limitation messaging to the user. Contains no
   ML or vision logic itself — it binds to view-models that expose
   already-processed results.

2. **Camera Capture Service**
   Owns the webcam device via OpenCvSharp5 `VideoCapture`, produces frames
   at a controlled rate, and exposes them as a stream/event source. Handles
   device enumeration, start/stop, and camera-unavailable error states.

3. **Hand Detection and Landmark Extraction**
   Runs the ONNX-converted MediaPipe palm-detector model to locate the
   hand region in a frame, crops/aligns it, then runs the ONNX-converted
   hand-landmark model to produce 21 3D keypoints per detected hand. This
   component re-implements only the pre/post-processing (NMS, cropping,
   coordinate mapping) that MediaPipe's own graph runtime would otherwise
   perform — see [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md) for why
   the graph runtime itself is not used.

4. **Data Preprocessing**
   Normalizes raw landmark coordinates (translation/scale/rotation
   normalization relative to the wrist/palm) into the fixed-size numeric
   input tensor the recognition models expect. Identical normalization
   must be used at training time (Python) and inference time (C#) — this
   is a correctness-critical seam and will be covered by tests that pin
   its exact output format.

5. **Alphabet Recognition Engine**
   Loads the static-gesture ONNX model and classifies a single normalized
   landmark frame into a letter (or "no confident match"). Static only —
   does not see time.

6. **Temporal Gesture Recognition Engine**
   Loads a sequence-based ONNX model (1D-CNN/TCN over a fixed-length
   window of normalized landmark frames) for gestures that require motion
   (J, Z, and future word-level gestures). Explicitly separate from the
   Alphabet Recognition Engine because the input shape, model type, and
   windowing/buffering logic are fundamentally different — collapsing
   these into one "recognition engine" would hide that difference.

7. **Text Construction Service**
   Accumulates recognized letters/words into a display buffer (e.g. basic
   debouncing of repeated detections, letter → word boundary heuristics).
   Explicitly does not attempt grammatical sentence construction — see the
   scope limitation in the root [README.md](../README.md).

8. **Model Management and Inference**
   Wraps `Microsoft.ML.OnnxRuntime` session creation/execution provider
   selection (CPU vs DirectML), model file loading/versioning, and
   provides a single inference abstraction the recognition engines call
   through, so adding a new model later means adding a new engine against
   this same abstraction, not touching ONNX Runtime setup code again.

9. **Configuration and Application Services**
   Application settings (camera device selection, model file paths,
   confidence thresholds), logging, and — if/when persistence is needed —
   SQLite-backed storage (e.g. a recognition history log). Not built until
   a concrete need exists in a later phase.

## 3. Data flow (high level)

```mermaid
flowchart LR
    Cam[Camera Capture Service] --> Det[Hand Detection and\nLandmark Extraction]
    Det --> Pre[Data Preprocessing /\nLandmark Normalization]
    Pre --> Alpha[Alphabet Recognition Engine]
    Pre --> Temp[Temporal Gesture\nRecognition Engine]
    Alpha --> Text[Text Construction Service]
    Temp --> Text
    Text --> UI[WPF Presentation Layer]
    Cam --> UI
    Det --> UI

    MM[Model Management /\nONNX Runtime Inference] --- Alpha
    MM --- Temp
    Cfg[Configuration and\nApplication Services] --- MM
    Cfg --- Cam
```

The UI receives both the raw/annotated camera feed (for live visual
feedback, including drawn landmarks) and the recognized-text stream; it
does not perform recognition itself.

## 4. Extensibility: adding a new recognition model

A future model (e.g. an isolated-word recognizer) is added by:
1. Defining its expected input tensor shape in the Data Preprocessing step
   (reusing existing landmark normalization if compatible).
2. Implementing a new engine against the Model Management inference
   abstraction (step 8 above) — no changes to Camera Capture, Hand
   Detection, or the WPF layer should be required.
3. Routing its output into the existing Text Construction Service, or
   extending that service's buffering logic if the new model operates on
   a different granularity (e.g. whole words instead of letters).

This is the acceptance bar for "architecture supports adding new models
without rewriting the application" (project requirement, Section 4):
a new engine class plus a routing change, not a structural rewrite.

## 5. What is deliberately out of scope for this architecture

- Multi-hand / two-handed sign recognition (ASL uses both hands for some
  signs) — not addressed in Phase 0's architecture; flagged as a future
  design question, not solved here.
- Non-manual markers (facial expression, mouth shapes) — out of scope for
  the entire project as currently defined.
- Any server/cloud component — this is a local desktop application only.
