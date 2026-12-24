# SignBridge AI — American Sign Language Recognition System

SignBridge AI is a Windows desktop application that recognizes American Sign
Language (ASL) fingerspelling and gestures from a webcam feed and converts
them into readable text, using C#/.NET and ONNX-based machine learning
inference.

**Project status: Phase 1 — Camera capture and hand landmark detection.
No sign/letter recognition exists yet; this phase proves the camera and
hand-tracking pipeline, nothing more.**

## What this project is

- A long-term, incrementally developed portfolio project.
- Starting milestone: static ASL alphabet recognition (A–Z) from a single
  webcam frame.
- Future milestones: dynamic/motion letters (J, Z), isolated word
  recognition, and simple sentence construction from recognized signs.

## What this project is explicitly NOT

ASL is a full natural language with its own grammar, non-manual markers
(facial expression, mouth morphemes), and spatial grammar that this project
does not model. Recognizing fingerspelled letters or isolated words and
concatenating them is **not** ASL translation and will never produce
grammatically correct ASL-to-English translation. This limitation will be
stated clearly in the application UI once built, not just in this document.

## Technology stack (see [docs/TECHNICAL_DECISIONS.md](docs/TECHNICAL_DECISIONS.md) for rationale)

| Layer | Choice |
|---|---|
| Language / runtime | C#, .NET 10 (LTS) |
| UI | WPF (Windows-only) |
| Camera capture / image preprocessing | OpenCvSharp5 (OpenCV 5.x binding) |
| Hand landmark detection | MediaPipe hand-landmark/palm-detector models, converted to ONNX (OpenCV Zoo distribution), run via ONNX Runtime — not the MediaPipe graph runtime itself |
| Static gesture classification | Custom classifier trained in Python, exported to ONNX, run via ONNX Runtime |
| Temporal/dynamic gesture recognition | 1D-CNN/TCN over landmark sequences (preferred over LSTM for ONNX export reliability), trained in Python, exported to ONNX |
| ML inference in C# | Microsoft.ML.OnnxRuntime (+ DirectML execution provider where available) |
| Local persistence | Microsoft.Data.Sqlite, if/when persistent app data is needed |
| Model training / dataset prep | Python (PyTorch), export to ONNX |

## Repository structure

```
/src/SignBridgeAI.App        WPF application (camera view, start/stop, overlay, status)
/src/SignBridgeAI.Vision     Class library: camera capture, hand detection/landmarks
/tests/SignBridgeAI.Vision.Tests   Unit + model-integration tests (xunit)
/models                      ONNX model files (NOT committed — see "Required model files" below)
/ml                           Python training/evaluation code (future phase; not started)
/docs                         Architecture, roadmap, dataset plan, technical decisions
SignBridgeAI.slnx             Solution file
/.gitignore
/README.md
```

## Required model files (not committed to this repository)

This project uses MediaPipe's palm-detector and hand-landmark models,
converted to ONNX by the **OpenCV Zoo** project and licensed under
**Apache License 2.0** (confirmed directly from the LICENSE files in
their source directories — not assumed). They are not committed here
because the project's own `.gitignore` excludes `*.onnx` files and
because committing third-party model binaries into a portfolio repo
is unnecessary; they are a few megabytes each and trivial to re-fetch.

Download them (Git LFS–backed files on GitHub, so fetch via
`media.githubusercontent.com`, not `raw.githubusercontent.com`, or they
resolve to a small LFS pointer file instead of the actual model):

```
mkdir -p models/palm_detection_mediapipe models/handpose_estimation_mediapipe

curl -L "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx" \
  -o models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx

curl -L "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx" \
  -o models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx
```

Source repository: https://github.com/opencv/opencv_zoo (directories
`models/palm_detection_mediapipe` and `models/handpose_estimation_mediapipe`).
Each directory's own `LICENSE` file states: "All files in this directory
are licensed under Apache 2.0 License" — confirmed by reading those files
directly, not inferred. The models are themselves derived from Google's
MediaPipe (also Apache 2.0 upstream); redistribution terms for the ONNX
conversion specifically were not re-litigated beyond the OpenCV Zoo's own
license statement, which is why this repository re-downloads rather than
redistributes them.

At runtime, `SignBridgeAI.Vision.HandTracking.ModelLocator` searches
upward from the running executable's folder for a `models` directory, so
no absolute path or environment variable needs to be configured for a
normal local checkout.

## Installation and running

1. Install the .NET 10 SDK (confirmed working: `Microsoft.DotNet.SDK.10`
   10.0.405, installed here via `winget install --id Microsoft.DotNet.SDK.10`).
2. Download the two ONNX model files as described above.
3. From the repository root:
   ```
   dotnet build SignBridgeAI.slnx
   dotnet test SignBridgeAI.slnx
   dotnet run --project src/SignBridgeAI.App
   ```
4. In the app, click **Start Camera**. Live video appears with a green
   bounding box and skeleton overlay drawn on any detected hand, plus a
   status bar showing FPS, detection latency, and hand count. Click
   **Stop Camera** to release the device cleanly.

If no camera is available, or OpenCV cannot open the configured device
index (0 by default), the app shows a "Camera unavailable" message in the
video area instead of crashing.

## Performance (Phase 1)

FPS is measured live, over a rolling 1-second window of frames actually
delivered by the camera — not a configured or assumed target — and shown
in the app's status bar together with the palm-detector + hand-landmark
model latency for the most recent frame.

**No live-webcam FPS/latency numbers or real-hand detection quality have
been measured yet.** Automated testing so far covers: a clean build, all
unit tests for the ported decode/geometry math, and an integration test
that loads both real ONNX models and runs them on a synthetic blank
frame (correctly returns zero hands — proving the pipeline executes
end-to-end against the real models, not proving detection accuracy on an
actual hand). Running the app against a live camera with a real hand in
frame, to get genuine FPS/latency and to confirm detection quality,
requires activating this machine's webcam and was intentionally left for
the project owner to do manually, not performed automatically. See the
Phase 1 report for this explicit scope boundary.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — system architecture, component responsibilities, data flow.
- [docs/ROADMAP.md](docs/ROADMAP.md) — development phases, dependencies, acceptance criteria.
- [docs/DATASET_PLAN.md](docs/DATASET_PLAN.md) — candidate ASL datasets, licensing status, leakage-avoidance strategy.
- [docs/TECHNICAL_DECISIONS.md](docs/TECHNICAL_DECISIONS.md) — technology choices, alternatives considered, and why.

## Development environment status

The .NET 10 SDK (10.0.405) is installed and verified on the development
machine, via the official `winget` package `Microsoft.DotNet.SDK.10`.
`SignBridgeAI.slnx` (three projects: `SignBridgeAI.App`,
`SignBridgeAI.Vision`, `SignBridgeAI.Vision.Tests`) builds cleanly with
`dotnet build` and all unit tests pass with `dotnet test`. OpenCvSharp5
(5.1.0.20261220), Microsoft.ML.OnnxRuntime (1.32.0), and their native
runtime/WPF-extension packages are restored and working — confirmed by
an actual build, not by registry metadata alone. Microsoft.Data.Sqlite is
still unused and unverified; it remains a documented future decision
(see docs/TECHNICAL_DECISIONS.md) until a phase that actually needs
persistence.

## Known limitations and unresolved issues (Phase 1)

- Only one hand is tracked by default (`MaxHands = 1` in
  `HandTrackingPipelineOptions`); the palm detector can find more, but
  the landmark model is only run for the first one found, to keep
  per-frame latency predictable on this milestone's hardware.
- The palm-detector→hand-landmark pipeline is a faithful, from-scratch
  C# port of the reference Python postprocessing math (see
  docs/TECHNICAL_DECISIONS.md, section 4, and the extensive unit tests
  in `tests/SignBridgeAI.Vision.Tests`), not a call into MediaPipe's own
  runtime. It has been verified against the real ONNX models with a
  blank-frame integration test (confirms the pipeline runs end-to-end
  and correctly reports zero hands when none are present). It has **not
  yet** been verified against a live camera with a real hand in frame —
  that requires activating this machine's webcam, which was deliberately
  left for the project owner to do manually (see "Performance" above).
  Until that happens, detection quality on an actual hand (as opposed to
  pipeline correctness on a blank frame) is unverified, not claimed.
- Detection confidence thresholds (`ScoreThreshold`/`NmsIouThreshold` for
  the palm detector, `ConfidenceThreshold` for the landmark model) use
  the reference implementation's defaults and have not been tuned for
  this project's specific use case yet.
- No multi-camera selection UI exists; the device index is fixed at 0.
- No automated CI pipeline runs the test suite yet; tests are run
  manually via `dotnet test`. The `RequiresModelFiles` trait on the
  integration tests marks which ones need the downloaded models and
  would need to be excluded from a CI run that does not fetch them.
- Camera and model resource cleanup (`IDisposable` on
  `CameraCaptureService`, `PalmDetector`, `HandLandmarkDetector`,
  `HandTrackingPipeline`) has been reviewed and exercised via Start/Stop
  in the app, but no automated test forces a resource leak to surface
  (e.g. repeated start/stop cycles under a memory profiler) — that is a
  reasonable addition for a later phase, not done here.
- Model/dependency licenses as currently understood: ONNX Runtime (MIT),
  OpenCvSharp5 (BSD-3-Clause), the two OpenCV Zoo ONNX models (Apache
  2.0, confirmed from their own LICENSE files — see "Required model
  files" above). These have not been re-verified by a lawyer; they are
  recorded here as read directly from each project's own license file.

## License

Not yet decided for this project's own source code. Dataset licensing is
tracked separately and per-dataset in
[docs/DATASET_PLAN.md](docs/DATASET_PLAN.md); no dataset will be
redistributed in this repository unless its license explicitly permits
it. Third-party model and package licenses are listed above.
