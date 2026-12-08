# Usage

Requires Python 3.10+ and numpy (`pip install -r requirements.txt`).
No installation is needed: `main.py` puts `src/` on the path. (Installing
with `pip install .` also works and provides the `speech-signal-lab`
console script.)

## Quick start

```bash
python main.py demo                     # end-to-end: data -> features -> report bundle
python main.py validate                 # 19 hand-checkable numerical checks
python scripts/run_tests.py             # full unit-test suite
python examples/run_examples.py         # regenerate examples/output/
```

`demo` writes its bundle to `examples/output/` by default: `report.md`,
`report.html`, `summary.json`, `evaluation.json`, `validation.json`,
`dataset_summary.json`, `features.csv`, `features.json`, and SVG charts
(confusion matrices, per-class accuracy, F0 contours, mel spectrogram,
waveform), plus the regenerable `dataset.npz` / `features.npz` archives.

## Step-by-step subcommands

State passes between steps through the `--out` directory:

```bash
python main.py generate  --out work/    # dataset.npz + metadata.json + summary
python main.py extract   --out work/    # features.npz + features.json + features.csv
python main.py train     --out work/    # fit k-NN + centroid, print held-out accuracy
python main.py evaluate  --out work/    # write evaluation.json
python main.py report    --out work/    # full report bundle (regenerates data in memory)
```

## Options

All subcommands accept:

| Flag | Default | Meaning |
|---|---|---|
| `--out` | `examples/output` | Output/state directory |
| `--seed` | 42 | Master dataset seed |
| `--n-per-class` | 30 | Utterances per emotion class |
| `--test-fraction` | 0.30 | Stratified held-out fraction |
| `--k` | 3 | Neighbourhood size for k-NN |

Example: `python main.py demo --seed 7 --n-per-class 50 --k 5 --out work/`

## Library use

```python
from speech_signal_lab import ExperimentConfig, run_experiment, run_checks

result = run_experiment(ExperimentConfig())
print(result.to_summary())          # accuracies, F0 errors, sizes
checks = run_checks()               # 19 (name, passed, detail) triples
```

Lower-level pieces are importable individually, e.g.
`speech_signal_lab.mfcc.compute_mfcc`, `speech_signal_lab.prosody.f0_track`,
`speech_signal_lab.synth.synthesize_utterance`.

## Reading the outputs

- `summary.json` — headline numbers (accuracies, F0 errors, split sizes).
- `evaluation.json` — per-class metrics and confusion matrices for both
  classifiers.
- `validation.json` — the 19 hand-checkable checks with details.
- `features.csv` — the 52-feature matrix with utterance ids and labels.
- `report.md` / `report.html` — the human-readable bundle; start here.

Remember: all data is synthetic. Accuracies describe this teaching task
only (see `docs/RESEARCH.md`).
