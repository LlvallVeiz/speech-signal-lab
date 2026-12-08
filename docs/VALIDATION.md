# Validation

Validation here means *internal, hand-checkable correctness*: formulas
against values derivable by hand, estimators against synthesis ground
truth, and bookkeeping against counts. It does **not** validate anything
about real human speech — the data is synthetic by design (see
`docs/RESEARCH.md`).

## The 19 checks (`python main.py validate`)

Reference run (seed 42): **19/19 passed**. Highlights:

| Check | Result (reference run) |
|---|---|
| mel(1000 Hz) ~= 1000 mel (HTK formula) | mel(1000) = 999.99 |
| mel -> Hz roundtrip | max abs error 1.82e-12 Hz |
| Mel filterbank | non-negative, peak 1.0, centres increasing (bins 2..231) |
| Hamming window | endpoints 0.0800, centre 1.0000 |
| Pre-emphasis of constant signal | [1.0, 0.03, 0.03, 0.03, 0.03] as derived |
| Framing count | 99 frames for 1 s at 25/10 ms, as derived |
| DCT-II of constant vector | only c0 non-zero (max \|c1..\| = 2.91e-15) |
| DCT-II orthonormality | max deviation 3.39e-15 |
| Delta of constant MFCC | exactly 0 |
| MFCC of steady 1000 Hz tone | finite; max per-coeff std 0.0000 over middle frames |
| F0 recovery, steady vowel 120 Hz | estimated 120.07 Hz (rel. error 0.0005) |
| F0 recovery, steady vowel 200 Hz | estimated 200.05 Hz (rel. error 0.0002) |
| RMS of sine | 0.5633 vs A/sqrt(2) = 0.5657 |
| ZCR of 1000 Hz sine | 0.1241 vs 2f/fs = 0.1250 |
| Spectral centroid of 1000 Hz tone | 999.9 Hz (FFT bin 31.2 Hz) |
| Confusion-matrix bookkeeping | row sums = class counts |
| k-NN on separable toy data | perfect fit |
| Seed reproducibility | 8 utterances identical sample-for-sample |
| Stratified split | disjoint, complete, exactly 30% test |

Full details land in `examples/output/validation.json` after a demo run.

## F0 recovery on the full synthetic dataset

Per-utterance mean F0 (autocorrelation estimate vs the true synthesis
contour mean), reference run, 120 utterances:

- Mean absolute relative error: **0.0183** (1.83%)
- Worst utterance: **0.0992** (9.92%)

Steady vowels are recovered almost exactly (above); moving contours with
vowel changes and 30 dB noise are harder, which is exactly the gap this
statistic is meant to expose.

## Held-out classification (reference run)

120 utterances (30/class), stratified 84 train / 36 test, 52 features:

| Classifier | Accuracy | Errors |
|---|---:|---|
| k-NN (k=3) | 0.889 (32/36) | sad->neutral x2, neutral->sad, happy->angry |
| nearest centroid | 0.972 (35/36) | sad->neutral x1 |

These numbers describe the synthetic task only. The synthetic classes are
deliberately separated, so high accuracy is expected; the residual
`sad`/`neutral` confusion is reported, not tuned away. Reproduce with
`python examples/run_examples.py`; per-class tables and confusion
matrices are in `examples/output/report.md`.

## Unit tests

97 tests (`python scripts/run_tests.py`) cover synthesis, DSP, MFCC,
prosody, classifiers, pipeline, reports/SVG/IO, and the CLI. The suite
includes the checks above plus property-style tests (mel monotonicity,
filterbank ranges, tie-breaking determinism, dataset save/load
roundtrips, full demo bundle generation in a temp directory).
