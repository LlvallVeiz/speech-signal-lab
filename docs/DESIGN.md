# Design

## Goal

An end-to-end, inspectable speech-signal lab: synthetic formant utterances
with known ground truth -> from-scratch MFCC + prosody features -> two
transparent classifiers -> held-out evaluation and reports. Every stage is
deterministic given the seed, and every number in the reports comes from
the run that produced them.

## Architecture

```
constants/config -> synth -> dataset -> features (mfcc + prosody)
                                            |
                              pipeline (split, standardize, classify)
                                            |
                        report + svgplot + io_utils -> CLI / examples
```

- `constants.py` — labels, vowel formants, emotion profiles (the invented
  teaching parameters, kept in one auditable place).
- `config.py` — frozen dataclasses (`AudioConfig`, `MFCCConfig`,
  `ProsodyConfig`, `DatasetConfig`, `ExperimentConfig`).
- `synth.py` — F0 contours, harmonic glottal source, resonator cascade,
  utterance/vowel/tone synthesis.
- `dataset.py` — `Utterance` dataclass, balanced seeded generation,
  stratified split, summaries.
- `dsp.py` — pre-emphasis, framing, Hamming window, power spectrum, mel
  scale + filterbank, DCT-II matrix.
- `mfcc.py` — log-mel spectrogram, MFCC, deltas.
- `prosody.py` — RMS, ZCR, spectral centroid, autocorrelation F0, F0
  summaries.
- `features.py` — per-utterance 52-dim feature vectors with stable names.
- `classify.py` — standardizer, k-NN, nearest centroid, confusion matrix
  and metrics.
- `pipeline.py` — `run_experiment` wiring everything together and
  computing F0-recovery errors against ground truth.
- `validate.py` — 19 hand-checkable checks (mel anchor, DCT properties,
  F0 recovery on steady vowels, bookkeeping, reproducibility).
- `report.py`, `svgplot.py` — Markdown/HTML reports and hand-written SVG
  charts (no plotting library).
- `io_utils.py` — JSON/CSV/text writing, dataset save/load (npz + JSON).
- `cli.py` — `generate / extract / train / evaluate / report / validate /
  demo` subcommands; state passes through the output directory.

## Key decisions

- **numpy only.** FFTs and linear algebra come from numpy; everything
  else (DCT, filterbank, F0, classifiers, SVG) is written out so it can
  be read and tested. No librosa, no scikit-learn, no matplotlib.
- **Resonators by convolution.** The two-pole resonator is applied via
  its analytic impulse response and `np.convolve` instead of a Python
  sample loop: same mathematics, C speed, and the impulse response is
  itself testable (decay check).
- **Per-utterance seeds.** Each utterance's RNG derives from
  `(master_seed, label, index)`, so generation order or parallelism can
  never change the audio; a validation check regenerates a dataset and
  compares waveforms sample-for-sample.
- **Ground truth travels with the data.** `Utterance.params` records the
  true F0 statistics and vowel sequence, enabling honest F0-recovery
  errors in every report.
- **Standardization fitted on train only.** Test features are transformed
  with training statistics, the standard leak-free protocol.
- **Honest baselines.** k-NN and nearest-centroid are reported side by
  side exactly as measured; the harder synthetic class (`sad`) is allowed
  to look hard.
- **Example outputs exclude the waveform archive.** `examples/output/`
  holds reports, JSON, CSV, and SVGs; the 12 MB `dataset.npz` is
  regenerable bit-for-bit with `python main.py generate` and is not
  committed.

## Testing strategy

97 unit tests across 7 files cover synthesis (reproducibility, ground
truth consistency), DSP (hand-computed values), MFCC (stability on steady
tones, vowel separation), prosody (F0 recovery within 3% on steady
vowels), classifiers (clusters, tie-breaking, metric bookkeeping), the
pipeline (split sizes, reproducibility), reports/SVG/IO (roundtrips), and
the CLI (full demo bundle in a temp directory). `validate.py` repeats the
most hand-checkable subset as a user-facing command.
