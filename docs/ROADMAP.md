# SignBridge AI — Development Roadmap

This roadmap defines phases, their dependencies, and measurable completion
criteria. Phases are sequential; a phase does not start until the previous
one is reviewed and approved. Scope within a phase is deliberately narrow —
see [README.md](../README.md) and [ARCHITECTURE.md](ARCHITECTURE.md) for
why incremental scope matters here.

## Phase 0 — Foundation, Requirements, and Technical Architecture (this phase)

**Scope:** Documentation and technical investigation only. No application
or ML code.

**Deliverables:** README.md, docs/ARCHITECTURE.md, docs/ROADMAP.md,
docs/DATASET_PLAN.md, docs/TECHNICAL_DECISIONS.md, .gitignore, local Git
repository initialized with the verified project identity.

**Completion criteria:**
- All five documents exist with project-specific (not generic) content.
- Every major technology choice has a documented rationale and at least
  one alternative considered.
- Every unverifiable claim is explicitly flagged as unresolved rather than
  asserted as fact.
- User has reviewed and approved this phase before Phase 1 begins.

**Known unresolved items exiting this phase:** dataset licenses not
confirmed first-hand; MediaPipe ONNX model redistribution terms not
confirmed. (Resolved during this phase: the .NET 10 SDK is now installed
and verified, including WPF support via `Microsoft.WindowsDesktop.App`;
the official GitHub repository is public, accessible, and holds this
phase's commit.)

## Phase 1 — Development Environment and Project Skeleton

**Scope:** Install and verify the .NET 10 SDK; create the WPF solution
skeleton with the component boundaries defined in ARCHITECTURE.md as
empty/stub projects; add OpenCvSharp5 and confirm camera capture works
(raw feed only, no detection yet); set up the Python training environment
structure under `/ml`.

**Depends on:** Phase 0 approval; user confirmation of GitHub repository
access.

**Completion criteria:**
- `dotnet --version` reports an installed .NET 10 SDK on the dev machine.
- A WPF app launches, opens the default webcam via OpenCvSharp5, and
  displays the live feed in the UI.
- Solution structure matches the component boundaries in
  ARCHITECTURE.md (even if most projects are near-empty stubs).
- A basic test project exists and runs (even a trivial smoke test), to
  establish the testing setup before real logic is added.
- `.gitignore` confirmed to exclude build artifacts, `bin/`, `obj/`, and
  any local secrets/config.

## Phase 2 — Hand Detection and Landmark Extraction

**Scope:** Integrate the ONNX-converted MediaPipe palm-detector and
hand-landmark models via ONNX Runtime, per the decision in
TECHNICAL_DECISIONS.md section 4. Implement the detector→crop→landmark
staging logic in C#. Overlay detected landmarks on the live feed in the
WPF UI for visual verification.

**Depends on:** Phase 1 completion; confirmation that the OpenCV Zoo ONNX
models are usable under their license for this project.

**Completion criteria:**
- Hand landmarks are visibly and correctly overlaid on a live webcam feed
  for a single hand, at an interactively usable frame rate (target: no
  worse than noticeably laggy to a human eye — exact fps target to be set
  once hardware is tested, not assumed now).
- Landmark extraction has at least a basic automated test using fixed
  sample images with known expected hand presence/absence.
- Documented, measured frame rate on the actual development hardware.

## Phase 3 — Static Alphabet Recognition (A–Z excluding J, Z)

**Scope:** Finalize dataset selection per DATASET_PLAN.md (including
first-hand license confirmation); build the Python training pipeline with
signer/session-aware train/test splitting; train a static classifier on
normalized landmarks; export to ONNX; integrate as the Alphabet
Recognition Engine; display recognized letters in the UI.

**Depends on:** Phase 2 completion; a dataset with a confirmed, usable
license.

**Completion criteria:**
- Training pipeline is reproducible (documented steps, fixed random
  seeds, recorded dataset version/split).
- Reported accuracy is measured on a held-out signer/session the model
  never trained on, not a random image-level split (per
  DATASET_PLAN.md section 4) — both numbers (within-signer and
  cross-signer, if available) are reported, not just the better one.
- The model correctly abstains (reports low confidence / "no match")
  on a no-hand or ambiguous frame, rather than forcing a letter guess.
- Unit tests cover the preprocessing/normalization function with fixed
  input/output pairs, since training and inference must normalize
  identically.

## Phase 4 — Dynamic Letters (J, Z) and Temporal Engine

**Scope:** Source or construct a suitable short-sequence dataset for J
and Z; build the Temporal Gesture Recognition Engine (1D-CNN/TCN per
TECHNICAL_DECISIONS.md section 5); integrate windowed inference alongside
the static engine.

**Depends on:** Phase 3 completion; a resolved data source for J/Z motion
sequences (unresolved as of Phase 0 — see DATASET_PLAN.md section 5).

**Completion criteria:**
- J and Z are recognized from motion, not a static pose.
- The engine correctly distinguishes a J/Z gesture in progress from a
  static letter being held, in a basic manual test script (documented,
  not just claimed).
- Accuracy reported per the same signer/session-aware standard as Phase 3.

## Phase 5 — Isolated Word Recognition (exploratory)

**Scope:** Investigate suitable word-level datasets (e.g. word-level
subsets of existing isolated-sign datasets) and temporal model
architectures beyond single-letter gestures. This phase starts with
research/evaluation, not implementation, because feasibility (dataset
availability, vocabulary size, accuracy) is not yet established.

**Depends on:** Phase 4 completion.

**Completion criteria (for the research sub-phase):** a documented,
evidence-based decision on whether word recognition is feasible within
this project's scope and resources, what vocabulary size is realistic,
and what dataset(s) would be used — before any training code is written.

## Phase 6 — Sentence Construction, Performance Optimization, and Final Evaluation

**Scope:** Extend the Text Construction Service from letter/word buffering
into basic sentence-level text assembly (accumulating recognized
letters/words into readable sentences with debouncing and letter/word
boundary handling) — explicitly scoped as text assembly, not grammatical
ASL-to-English translation, per the limitation stated in
[README.md](../README.md). Profile and optimize the end-to-end pipeline
(capture → landmark extraction → inference → UI) for real-time responsiveness
on typical consumer hardware, addressing any bottlenecks identified in
Phases 2–5's measured frame rates. Run a final, comprehensive evaluation
of all recognition engines (static, temporal, word, as applicable) using
the signer/session-aware methodology established in
[DATASET_PLAN.md](DATASET_PLAN.md). Finalize UI/UX, add configuration
(camera selection, confidence thresholds), add SQLite-backed history if
justified by then, and write user-facing documentation covering the
system's actual capabilities and limitations.

**Depends on:** Phase 3 (minimum) through Phase 5 (if word recognition is
pursued).

**Completion criteria:**
- Recognized letters/words are assembled into a readable running sentence
  buffer in the UI, with the UI explicitly disclosing that this is text
  assembly, not grammatical ASL translation.
- A documented before/after performance measurement (frame rate and/or
  end-to-end recognition latency) on the actual development hardware,
  showing the effect of whatever optimization was applied — not just a
  claim that it "feels faster."
- A final evaluation report covering every recognition engine built,
  with cross-signer/session accuracy numbers, not just training-set
  performance.
- A user unfamiliar with the project can follow the README to set up and
  run the application.
- The UI clearly states supported vocabulary and known limitations
  (per the scope statement in README.md) rather than implying general
  ASL translation.

## Cross-cutting, every phase

- No phase is marked complete based on a claim alone — completion criteria
  above must be actually checked (tests run, accuracy measured, UI
  observed) before moving on.
- Git commits for a phase use conventional-commit prefixes and describe
  the actual change, per the project's Git rules.
- Any technology or scope decision not already approved in Phase 0's
  TECHNICAL_DECISIONS.md requires explicit approval before implementation.
