# SignBridge AI — Dataset Plan

Status: Phase 0 research. **No dataset has been downloaded, redistributed,
or had its license confirmed first-hand from its authoritative source yet.**
Every license claim below came from secondary catalogs/mirrors found during
research, not from opening the live dataset page directly — this must be
done before any dataset is actually used for training, and before any
license claim here is repeated in public-facing documentation.

## 1. Candidate datasets

### 1.1 Kaggle "ASL Alphabet" (grassknoted/asl-alphabet)
- ~87,000 RGB images, 200×200px, 29 classes (A–Z, SPACE, DELETE, NOTHING).
- **Problem: J and Z are included as static poses**, even though both are
  dynamic (motion-based) letters in real ASL. Using these images as static
  training examples would mislabel a motion gesture as a static one.
- License: unconfirmed. Secondary mirrors show no explicit license file.
  Must be checked on the live Kaggle page before use.
- Leakage risk: **high**. Images are burst-captured frames from a small
  number of recording sessions against plain backgrounds, so near-duplicate
  frames of the same signer/session exist across the dataset. A random
  image-level train/test split will leak session identity, not just
  gesture identity, into the test set, producing inflated (>99%) accuracy
  that will not hold on a new signer or background. Any split must be done
  by signer/session, not by shuffled image.

### 1.2 Kaggle "Sign Language MNIST" (datamunge)
- 34,627 grayscale 28×28 images, 24 classes.
- Correctly **excludes J and Z** (motion letters) — the most
  methodologically sound choice of label set found among the candidates.
- License: conflicting — some catalogs list CC0, others CC BY-SA 4.0.
  Unresolved; must be checked directly on Kaggle before use.
- Resolution (28×28 grayscale) is too low to be useful for this project's
  landmark-based pipeline, and it carries the same burst-capture
  duplication risk as its source dataset. Likely not usable as-is for a
  landmark-feature approach; may still be useful only as a reference for
  which classes to exclude.

### 1.3 Massey University ASL Hand Gesture Dataset
- 2,425 images, **5 distinct signers**, plain background, varied lighting.
  Academic dataset (Barczak et al., 2011).
- Multi-signer is a real advantage over the Kaggle sets for testing
  generalization across signers.
- License: not retrievable from secondary search; the authoritative page
  (Massey Research Online, handle hdl.handle.net/10179/4514) must be
  opened directly to confirm reuse terms before this dataset is adopted.
- Small size limits its use to supplementary validation rather than
  primary training data.

### 1.4 IEEE DataPort "Static Hand Gesture ASL"
- Identified as a candidate but license and exact contents were not
  retrievable from secondary search. May require an IEEE account to
  access. **Fully unresolved** — needs direct inspection.

### 1.5 Mendeley "American Sign Language Alphabet Dataset" (keypoints variant)
- At least one Mendeley-hosted ASL alphabet dataset reports a **CC BY 4.0**
  license — the clearest, most reusable license signal found among all
  candidates (attribution required, but otherwise unrestricted). One
  variant reportedly includes extracted hand keypoints alongside the
  source images, which would reduce the need for in-house landmark
  extraction on at least that portion of the data.
- Still unresolved: exact class list (does it include or exclude J/Z?),
  number of distinct signers, and image count. Must be confirmed on the
  live Mendeley page before being treated as the primary dataset.

## 2. Pre-extracted landmark datasets (to avoid in-house extraction)

No ready-made MediaPipe-landmark dataset for **isolated ASL alphabet
letters** was found. A Zenodo-hosted landmark CSV exists for Arabic Sign
Language (28 letters, 21 keypoints) — relevant only as a schema reference,
not usable data for this project. Kaggle's "ASL Signs" / "ASL
Fingerspelling" competition datasets store MediaPipe landmarks in Parquet,
but at word/phrase level, not isolated letters, and are a different task
from the alphabet-recognition milestone.

**Conclusion:** landmark extraction must be performed in-house, by running
the hand-detection pipeline (see
[ARCHITECTURE.md](ARCHITECTURE.md#2-component-responsibilities), item 3)
over raw images from whichever dataset is selected. There is no shortcut
dataset to adopt as-is for the alphabet milestone.

## 3. Recommendation for the alphabet milestone

1. **Primary candidate (pending license confirmation): Mendeley ASL
   alphabet/keypoints dataset (1.5)** — best license signal (CC BY 4.0) of
   any candidate found. Before adoption: confirm class list (J/Z
   handling), signer count, and image count directly on the live page.
2. **Secondary/supplementary: Massey dataset (1.3)**, specifically for
   its multi-signer diversity, to use as an out-of-distribution validation
   set rather than training data — a model trained only on dataset (1.5)
   and tested on Massey's different signers is a much more honest
   generalization test than a random split within a single dataset.
3. **Do not use grassknoted/asl-alphabet (1.1) or Sign Language MNIST
   (1.2) as the primary training set** given their unresolved licenses and
   confirmed burst-capture leakage risk. They may be considered later only
   as supplementary data, with signer/session-aware splitting, and only
   after their license terms are directly confirmed.
4. **J and Z are excluded from the static Alphabet Recognition Engine's
   label set entirely.** They are handled later by the Temporal Gesture
   Recognition Engine once a suitable short-video/landmark-sequence source
   for them is identified — not yet sourced as of this phase. This is an
   open item for a future phase, not solved here.

## 4. Train/test methodology requirements (apply to whichever dataset is chosen)

- Split by **signer or recording session**, never by randomly shuffled
  individual images, to prevent near-duplicate frames from leaking
  between train and test sets.
- Report accuracy on a held-out signer/session the model has never seen,
  not just a held-out image subset.
- If only single-signer data is available for primary training, explicitly
  disclose that the measured accuracy reflects within-signer performance
  and is not evidence of cross-signer generalization, and seek out
  additional signers (e.g. via the Massey set or self-collected data) for
  a genuine generalization check before claiming the model "works."

## 5. Open items requiring resolution before implementation

- Direct, first-hand confirmation of every license claim above from its
  authoritative source page (none confirmed first-hand in this phase).
- Exact class coverage and signer count for the Mendeley dataset.
- A source for J/Z (and eventually word-level) temporal/video data —
  not identified in this phase.
- Whether any self-collected data (e.g. recording the signers available
  to this project) will be needed to supplement signer diversity — not
  decided; requires discussion before Phase 1 data work begins.
