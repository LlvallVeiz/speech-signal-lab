# Data

This project ships **no recorded speech**. All audio is synthesized at run
time by the formant synthesizer in `src/speech_signal_lab/synth.py`, so the
dataset is fully reproducible from its seed (default 42) and every
utterance carries known ground-truth parameters (true F0 track statistics,
vowel sequence, duration, energy).

Running `python main.py generate` (or the demo/examples) writes:

- `dataset.npz` — one waveform array per utterance id (e.g. `happy-007`),
  float64 samples at 16 kHz in [-1, 1].
- `metadata.json` — per-utterance label and true synthesis parameters.
- `dataset_summary.json` — per-class counts, mean durations, mean true F0.

Real emotional-speech corpora such as RAVDESS (Livingstone & Russo, 2018)
exist for research on human voices; this lab deliberately does not use
them, because its purpose is teaching the signal-processing chain against
ground truth that is known exactly. See `docs/RESEARCH.md`.
