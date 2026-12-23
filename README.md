# SignBridge AI — American Sign Language Recognition System

SignBridge AI is a Windows desktop application that recognizes American Sign
Language (ASL) fingerspelling and gestures from a webcam feed and converts
them into readable text, using C#/.NET and ONNX-based machine learning
inference.

**Project status: Phase 0 — Foundation and architecture. No recognition
functionality is implemented yet.**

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

## Repository structure (planned; created incrementally per phase)

```
/src                  C# WPF solution (created in a later phase)
/ml                   Python training/evaluation code and notebooks
/docs                 Architecture, roadmap, dataset plan, technical decisions
/.gitignore
/README.md
```

No application or ML code exists yet — this phase produced only
documentation.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — system architecture, component responsibilities, data flow.
- [docs/ROADMAP.md](docs/ROADMAP.md) — development phases, dependencies, acceptance criteria.
- [docs/DATASET_PLAN.md](docs/DATASET_PLAN.md) — candidate ASL datasets, licensing status, leakage-avoidance strategy.
- [docs/TECHNICAL_DECISIONS.md](docs/TECHNICAL_DECISIONS.md) — technology choices, alternatives considered, and why.

## Development environment status

The .NET 10 SDK (10.0.405) is installed and verified on the development
machine, via the official `winget` package `Microsoft.DotNet.SDK.10`;
`dotnet --info` confirms `Microsoft.WindowsDesktop.App 10.0.16` (WPF
support) is present. No Visual Studio IDE is installed — the SDK/CLI is
sufficient for the command-line build/test workflow used so far. Other
package compatibility claims in this documentation (ONNX Runtime,
OpenCvSharp5, Microsoft.Data.Sqlite) are still based on published
package/registry information only and must be re-verified against an
actual restored project once the Phase 1 solution skeleton exists.

## License

Not yet decided for the source code. Dataset licensing is tracked separately
and per-dataset in [docs/DATASET_PLAN.md](docs/DATASET_PLAN.md); no dataset
will be redistributed in this repository unless its license explicitly
permits it.
