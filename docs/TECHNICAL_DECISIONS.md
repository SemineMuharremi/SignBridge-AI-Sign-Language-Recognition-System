# SignBridge AI — Technical Decisions

Status: Phase 0. Most facts below are based on published package/registry
information gathered during research on 2026-12-24. The .NET 10 SDK has
since been installed and verified on the development machine (section 1);
all other package compatibility claims (ONNX Runtime, OpenCvSharp5,
Microsoft.Data.Sqlite) remain unverified against an actual restored
project and should be re-checked on NuGet at implementation time rather
than trusted as pinned here.

## 1. C# + .NET 10 (LTS) + WPF

**Decision:** Use .NET 10 (LTS) with WPF for the desktop UI, as mandated by
the project brief.

**Verified:** .NET 10 is a real, released LTS version (released November
2025; exact end-of-support date reported inconsistently across sources as
either Nov 10 or Nov 14, 2028 — confirm on the official .NET support
policy page before citing a specific date publicly). The .NET 10 SDK
(10.0.405) was installed on the development machine via the official
`winget` package `Microsoft.DotNet.SDK.10` and confirmed with
`dotnet --info`: it reports `Microsoft.WindowsDesktop.App 10.0.16`
installed alongside the ASP.NET Core and base runtimes, confirming WPF
support on .NET 10 on this machine (Windows 11, build 10.0.26300) is real,
not assumed.

**Not independently verified:** the exact minimum supported Windows build
for a published/deployed .NET 10 WPF app (as opposed to running on this
development machine's Windows 11 10.0.26300) was not confirmed from
Microsoft's official documentation.

**Alternatives considered:** .NET Framework (rejected — legacy, no longer
the Microsoft-recommended target, worse ONNX Runtime/OpenCvSharp package
support going forward). WinUI 3 (rejected — the project brief mandates
WPF, and WinUI 3 would add packaging/deployment complexity not justified
for this project's scope).

## 2. ONNX Runtime for inference (not ML.NET)

**Decision:** Use `Microsoft.ML.OnnxRuntime` (CPU) with the
`Microsoft.ML.OnnxRuntime.DirectML` execution provider as an option for
GPU acceleration on Windows. Do **not** take a dependency on ML.NET.

**Why:** All models in this project are trained in Python (PyTorch) and
exported to ONNX; C# only needs to load an ONNX model and run tensor-in/
tensor-out inference. ML.NET's value proposition is its `IDataView`
pipeline and in-process training API — neither is used here. Adding
ML.NET merely to call its `OnnxTransformer` wrapper around ONNX Runtime
would add a second abstraction layer and dependency surface for no
functional benefit. Plain ONNX Runtime is simpler and sufficient.

**Verified:** Both ONNX Runtime and ML.NET are actively released projects
(ONNX Runtime DirectML package and plain ML.NET packages both show recent
2026 releases). DirectML is Windows-only and GPU-accelerated via DirectX
12, which fits this Windows-only desktop application.

**Not independently verified:** exact current stable version numbers (the
DirectML and Managed sub-packages were found at different version
numbers, which is expected — they are released independently — but the
precise current versions should be re-checked at implementation time, not
assumed from this document). Real-world webcam-rate (~30fps) throughput
on typical laptop hardware was not benchmarked in this phase.

**Alternatives considered:** TorchSharp (rejected — would require shipping
a PyTorch-compatible native runtime for inference-only use; ONNX is the
lighter-weight, purpose-built inference format and is what the project
brief specifies). ML.NET as the primary inference layer (rejected, see
above).

## 3. OpenCvSharp5 for camera capture and preprocessing

**Decision:** Use OpenCvSharp5 (the actively developed line of the
`shimat/opencvsharp` project, targeting OpenCV 5.x and .NET 8+) for webcam
capture (`VideoCapture`) and image preprocessing (resize, color
conversion, cropping). OpenCvSharp4 (OpenCV 4.13, maintenance mode) is
noted as a fallback only if OpenCvSharp5 proves incompatible with .NET 10
at implementation time.

**Why:** It is the most actively maintained general-purpose OpenCV
binding for .NET found, BSD-3-Clause licensed, and used purely for camera
I/O and classical image preprocessing — not for hand detection itself
(see decision 4).

**Not independently verified:** the exact current patch version (NuGet
feeds disagreed in research; confirm directly on nuget.org at
implementation time).

## 4. Hand landmark detection: ONNX-converted MediaPipe models, not the MediaPipe runtime

**Decision:** Do not use MediaPipe's own graph runtime or any
Unity-coupled community C# wrapper. Instead, use the MediaPipe
palm-detector and hand-landmark models **as already converted to ONNX**
(distributed via the OpenCV Zoo), run through `Microsoft.ML.OnnxRuntime`
directly, with the detector→crop→landmark staging logic (non-max
suppression, cropping, coordinate mapping) re-implemented in C#.

**Why this, and not the obvious-seeming alternatives:**
- **No official C#/.NET MediaPipe binding exists.** Google ships MediaPipe
  Tasks officially only for Python, Web/JS, Android, and C++.
- **Community C# wrappers (e.g. homuler/MediaPipeUnityPlugin,
  `Mediapipe.Net` on NuGet) are Unity-shaped**, not standalone .NET
  libraries — adopting one means accepting Unity's native-plugin loading
  and marshaling model inside a plain WPF app, or reworking the wrapper
  significantly. This was judged too high-risk and high-maintenance for a
  portfolio project's long-term maintainability.
- **A P/Invoke bridge to MediaPipe's native C++** is possible in theory but
  MediaPipe's C++ build (Bazel, `.pbtxt` calculator-graph configs) is not
  designed for a simple P/Invoke surface — rejected as disproportionately
  complex.
- **A Python subprocess/IPC bridge** (C# app talks to a local Python
  process running real `mediapipe` over stdio/socket/gRPC) is a legitimate
  fallback and is documented here as the fallback plan if the ONNX path
  below proves insufficient, but it adds a Python runtime dependency and
  an IPC failure surface to what is supposed to be a C#/.NET desktop app.
- **The chosen path is verified to exist today:** the OpenCV Zoo publishes
  MediaPipe's palm-detector and hand-landmark models already converted to
  ONNX (including quantized variants), specifically for use outside
  MediaPipe's own runtime. This keeps the entire runtime path in C#/.NET +
  ONNX Runtime with no Python or native-bridge dependency, at the cost of
  having to re-implement the pre/post-processing MediaPipe's graph runtime
  would otherwise handle.
- An alternative non-MediaPipe ONNX hand-landmark model (Unity Sentis'
  published `hand_landmark.onnx`, Apache-2.0) was also found and is noted
  as a possible drop-in alternative if the OpenCV Zoo models prove
  unsuitable.

**License note (unresolved):** the OpenCV Zoo ONNX conversions derive from
Google's MediaPipe models (upstream Apache-2.0). Redistribution terms for
the converted ONNX files specifically should be double-checked before any
distribution of this project beyond a personal portfolio context.

**Risk being accepted:** more custom C# code is required (re-implementing
detector→crop→landmark staging) than a true official binding would need.
This is an explicit, documented trade-off for avoiding a Python/Unity
runtime dependency, not an oversight.

## 5. Temporal/dynamic gesture model: 1D-CNN/TCN over landmark sequences, not LSTM, for the ONNX path

**Decision:** For J, Z, and future word-level dynamic gestures, prefer a
1D-CNN or Temporal Convolutional Network (TCN) over a fixed-length window
of normalized landmark frames, trained in PyTorch and exported to ONNX,
over an LSTM/GRU-based model.

**Why:** LSTM/GRU export from PyTorch to ONNX is technically possible but
is a known friction point: ONNX Runtime does not persist RNN hidden/cell
state between inference calls — the state (h0/c0) must be exported as
explicit named inputs/outputs and threaded through by the calling C# code
on every call, which is easy to get subtly wrong (multiple real-world
reports of "the model doesn't remember state" trace to exactly this). A
fixed-window 1D-CNN/TCN is stateless per inference call — a single forward
pass, no hidden-state plumbing required in C# — which is simpler and more
robust to get right in an inference runtime that was not primarily
designed around persistent RNN state.

**Not resolved:** ST-GCN (skeleton-based graph convolutional networks),
which are a natural fit for landmark-based gesture recognition, were
flagged as a candidate but not evaluated for ONNX-export viability in this
phase. This is an open research item for the phase in which temporal
recognition is actually implemented, not a decision made now.

**Consequence for the architecture:** this is why the Temporal Gesture
Recognition Engine is a separate component from the Alphabet Recognition
Engine (see [ARCHITECTURE.md](ARCHITECTURE.md)) — the input shape (a
sequence window vs. a single frame) and buffering logic are fundamentally
different, not just a different model file.

## 6. SQLite via Microsoft.Data.Sqlite

**Decision:** If/when persistent application data is needed (e.g. a
recognition history log or user settings beyond simple config), use
`Microsoft.Data.Sqlite`, not the older `System.Data.SQLite`.

**Why:** It is the actively maintained, Microsoft-supported ADO.NET
provider for SQLite with current releases tracking recent .NET versions.
Not built in this phase — no concrete persistence need exists yet; this
decision is recorded now only because the project brief asked the
technology direction to be evaluated up front.

**Not independently verified:** exact current stable version and net10.0
TFM support should be re-checked on NuGet at implementation time.

## 7. Python's role is training-only, not a runtime dependency

**Decision:** Python (PyTorch) is used only for dataset preparation,
model training, and evaluation. The shipped application has no Python
runtime dependency — all inference happens via ONNX Runtime in C#.

**Why:** This keeps the deployable application a self-contained .NET/WPF
app, consistent with the project brief's "Python may be used for dataset
preparation and model training when technically justified" — technically
justified here because Python/PyTorch has by far the most mature ONNX
export tooling, and no comparably mature training ecosystem exists purely
in C#/.NET for this kind of model.

## 8. Known unresolved items carried forward from this phase

- The .NET 10 SDK (10.0.405) is now installed and verified on the
  development machine, confirming WPF availability on .NET 10 (section 1).
  ONNX Runtime, OpenCvSharp5, and Microsoft.Data.Sqlite compatibility
  claims are still from published package metadata only, not from an
  actual restored/built project — this remains open until Phase 1 creates
  the project skeleton.
- Exact current NuGet package versions for every dependency listed above
  should be re-checked at the time code is actually written, not assumed
  from this document.
- MediaPipe-model-derived ONNX file redistribution/license terms are not
  yet confirmed.
- ST-GCN as a temporal-model alternative is not yet evaluated.
