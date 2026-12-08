#!/usr/bin/env python3
"""Regenerate all example outputs from a real seeded run (no hand-written
numbers). Writes the dataset, features, evaluation, validation results,
Markdown/HTML reports, and SVG charts into ``examples/output/``.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from speech_signal_lab.cli import write_report_bundle
from speech_signal_lab.config import ExperimentConfig
from speech_signal_lab.dataset import generate_dataset
from speech_signal_lab.features import extract_dataset, feature_names
from speech_signal_lab.io_utils import write_features_csv, write_json
from speech_signal_lab.pipeline import run_experiment
from speech_signal_lab.report import summary_table_md
from speech_signal_lab.validate import run_checks


def main():
    out = os.path.join(ROOT, "examples", "output")
    cfg = ExperimentConfig()
    utterances = generate_dataset(cfg.dataset)
    # The 12 MB waveform archive is not committed as an example output;
    # `python main.py generate` recreates it bit-for-bit from the seed.
    X, y, ids, _ = extract_dataset(utterances, cfg)
    names = feature_names(cfg)
    write_json({"ids": ids, "labels": y, "feature_names": names},
               os.path.join(out, "features.json"))
    write_features_csv(ids, y, X, names, os.path.join(out, "features.csv"))
    result = run_experiment(cfg, utterances=utterances)
    checks = run_checks()
    write_report_bundle(result, checks, utterances, out)
    print(summary_table_md(result))
    print(f"F0 recovery: mean rel. error {result.mean_f0_error:.4f}, "
          f"max {result.max_f0_error:.4f}")
    print(f"{sum(1 for c in checks if c[1])}/{len(checks)} validation checks passed")
    print(f"Outputs in {out}")


if __name__ == "__main__":
    main()
