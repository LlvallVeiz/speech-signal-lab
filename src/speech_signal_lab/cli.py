"""Command-line interface: generate / extract / train / evaluate / report /
validate / demo.

State passes between subcommands through an output directory holding
``dataset.npz`` + ``metadata.json`` (from ``generate``) and
``features.npz`` + ``features.json`` (from ``extract``). ``demo`` runs the
whole chain in memory and writes the full report bundle.
"""

import argparse
import json
import os
import sys

import numpy as np

from .classify import KNearestNeighbors, NearestCentroid, Standardizer, evaluate_predictions
from .config import DatasetConfig, ExperimentConfig
from .constants import LABELS
from .dataset import dataset_summary, generate_dataset
from .features import extract_dataset, feature_names
from .io_utils import ensure_dir, load_dataset, save_dataset, write_features_csv, write_json, write_text
from .mfcc import log_mel_spectrogram
from .pipeline import run_experiment
from .prosody import f0_track
from .report import report_html, report_md, summary_table_md
from .svgplot import bar_chart, confusion_matrix_svg, line_chart, mel_spectrogram_svg
from .validate import run_checks


def _config_from_args(args):
    return ExperimentConfig(
        dataset=DatasetConfig(
            n_per_class=args.n_per_class, seed=args.seed,
            test_fraction=args.test_fraction,
        ),
        knn_k=args.k,
    )


def _add_common(parser):
    parser.add_argument("--out", default="examples/output", help="output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-per-class", type=int, default=30)
    parser.add_argument("--test-fraction", type=float, default=0.30)
    parser.add_argument("--k", type=int, default=3, help="k for k-NN")


def cmd_generate(args):
    """Generate and save the synthetic dataset; print its summary."""
    cfg = _config_from_args(args)
    utterances = generate_dataset(cfg.dataset)
    save_dataset(utterances, args.out)
    summary = dataset_summary(utterances)
    write_json(summary, os.path.join(args.out, "dataset_summary.json"))
    print(json.dumps(summary, indent=2))
    print(f"Saved {len(utterances)} utterances to {args.out}")
    return 0


def cmd_extract(args):
    """Extract features from a saved dataset into features.npz/csv."""
    cfg = _config_from_args(args)
    utterances = load_dataset(args.out)
    X, y, ids, _ = extract_dataset(utterances, cfg)
    names = feature_names(cfg)
    np.savez_compressed(os.path.join(args.out, "features.npz"), X=X)
    write_json({"ids": ids, "labels": y, "feature_names": names},
               os.path.join(args.out, "features.json"))
    write_features_csv(ids, y, X, names, os.path.join(args.out, "features.csv"))
    print(f"Extracted {X.shape[0]} x {X.shape[1]} features to {args.out}")
    return 0


def _load_features(out):
    with open(os.path.join(out, "features.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    X = np.load(os.path.join(out, "features.npz"))["X"]
    return X, meta["labels"], meta["ids"], meta["feature_names"]


def _train_and_evaluate(args):
    """Shared train/evaluate core over saved features (seeded split)."""
    cfg = _config_from_args(args)
    X, y, ids, _ = _load_features(args.out)
    # Rebuild a stratified split over row indices with the dataset seed.
    rng = np.random.default_rng(cfg.dataset.seed)
    train_idx, test_idx = [], []
    for label in LABELS:
        rows = [i for i, lab in enumerate(y) if lab == label]
        order = rng.permutation(len(rows))
        n_test = int(round(cfg.dataset.test_fraction * len(rows)))
        test_rows = {rows[j] for j in order[:n_test]}
        for r in rows:
            (test_idx if r in test_rows else train_idx).append(r)
    standardizer = Standardizer()
    X_train = standardizer.fit_transform(X[train_idx])
    X_test = standardizer.transform(X[test_idx])
    y_train = [y[i] for i in train_idx]
    y_test = [y[i] for i in test_idx]
    knn = KNearestNeighbors(k=cfg.knn_k).fit(X_train, y_train)
    centroid = NearestCentroid().fit(X_train, y_train)
    return {
        "knn": evaluate_predictions(y_test, knn.predict(X_test)),
        "centroid": evaluate_predictions(y_test, centroid.predict(X_test)),
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "test_ids": [ids[i] for i in test_idx],
    }


def cmd_train(args):
    """Train both classifiers on saved features and print train-set fit."""
    results = _train_and_evaluate(args)
    print(f"Trained k-NN (k={args.k}) and nearest centroid on {results['n_train']} utterances")
    print(f"Held-out accuracy: k-NN {results['knn']['accuracy']:.3f}, "
          f"centroid {results['centroid']['accuracy']:.3f} (n={results['n_test']})")
    return 0


def cmd_evaluate(args):
    """Evaluate both classifiers and write evaluation.json."""
    results = _train_and_evaluate(args)
    write_json(results, os.path.join(args.out, "evaluation.json"))
    print(json.dumps(results, indent=2))
    return 0


def cmd_validate(args):
    """Run the hand-checkable validation suite; exit 1 on any failure."""
    checks = run_checks()
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")
    passed = sum(1 for _, ok, _ in checks if ok)
    print(f"{passed}/{len(checks)} checks passed")
    if getattr(args, "out", None):
        ensure_dir(args.out)
        write_json(
            [{"name": n, "passed": p, "detail": d} for n, p, d in checks],
            os.path.join(args.out, "validation.json"),
        )
    return 0 if passed == len(checks) else 1


def write_report_bundle(result, checks, utterances, out):
    """Write report.md/html, JSON summaries, and SVG charts to ``out``."""
    ensure_dir(out)
    write_text(report_md(result, checks), os.path.join(out, "report.md"))
    write_text(report_html(result, checks), os.path.join(out, "report.html"))
    write_json(result.to_summary(), os.path.join(out, "summary.json"))
    write_json(result.evaluations, os.path.join(out, "evaluation.json"))
    write_json(
        [{"name": n, "passed": p, "detail": d} for n, p, d in checks],
        os.path.join(out, "validation.json"),
    )
    write_json(result.summary, os.path.join(out, "dataset_summary.json"))
    for name in ("knn", "centroid"):
        ev = result.evaluations[name]
        write_text(
            confusion_matrix_svg(ev["confusion_matrix"], ev["labels"],
                                 title=f"Confusion matrix ({name})"),
            os.path.join(out, f"confusion_matrix_{name}.svg"),
        )
    knn_per_class = result.evaluations["knn"]["per_class"]
    write_text(
        bar_chart(
            list(knn_per_class.keys()),
            [knn_per_class[lab]["accuracy"] for lab in knn_per_class],
            title="k-NN per-class accuracy (held-out)", y_label="accuracy",
        ),
        os.path.join(out, "accuracy_by_class.svg"),
    )
    # Illustrative charts from the first utterance of each of two classes.
    cfg = result.config
    by_label = {}
    for u in utterances:
        by_label.setdefault(u.label, u)
    happy = by_label.get("happy")
    sad = by_label.get("sad")
    if happy is not None and sad is not None:
        _, f0_happy, _ = f0_track(happy.waveform, cfg.audio, cfg.prosody)
        _, f0_sad, _ = f0_track(sad.waveform, cfg.audio, cfg.prosody)
        write_text(
            line_chart(
                [("happy F0", f0_happy, "#2e7d32"), ("sad F0", f0_sad, "#1565c0")],
                title="Estimated F0 contours (example utterances)",
                x_label="frame", y_label="Hz",
            ),
            os.path.join(out, "f0_contours.svg"),
        )
        write_text(
            mel_spectrogram_svg(
                log_mel_spectrogram(happy.waveform, cfg.audio, cfg.mfcc),
                title=f"Log mel spectrogram ({happy.uid})",
            ),
            os.path.join(out, "mel_spectrogram.svg"),
        )
        step = max(1, happy.waveform.size // 800)
        write_text(
            line_chart(
                [("waveform", happy.waveform[::step], "#6a1b9a")],
                title=f"Waveform ({happy.uid}, downsampled x{step})",
                x_label="sample (downsampled)", y_label="amplitude",
            ),
            os.path.join(out, "waveform.svg"),
        )


def cmd_report(args):
    """Run the experiment and write the report bundle."""
    cfg = _config_from_args(args)
    utterances = generate_dataset(cfg.dataset)
    result = run_experiment(cfg, utterances=utterances)
    checks = run_checks()
    write_report_bundle(result, checks, utterances, args.out)
    print(summary_table_md(result))
    print(f"Report bundle written to {args.out}")
    return 0


def cmd_demo(args):
    """End-to-end demo: dataset -> features -> evaluation -> report bundle."""
    cfg = _config_from_args(args)
    utterances = generate_dataset(cfg.dataset)
    save_dataset(utterances, args.out)
    X, y, ids, _ = extract_dataset(utterances, cfg)
    names = feature_names(cfg)
    np.savez_compressed(os.path.join(args.out, "features.npz"), X=X)
    write_json({"ids": ids, "labels": y, "feature_names": names},
               os.path.join(args.out, "features.json"))
    write_features_csv(ids, y, X, names, os.path.join(args.out, "features.csv"))
    result = run_experiment(cfg, utterances=utterances)
    checks = run_checks()
    write_report_bundle(result, checks, utterances, args.out)
    print(summary_table_md(result))
    print(f"F0 recovery: mean rel. error {result.mean_f0_error:.4f}, "
          f"max {result.max_f0_error:.4f}")
    passed = sum(1 for _, ok, _ in checks if ok)
    print(f"Validation: {passed}/{len(checks)} checks passed")
    print(f"Demo outputs in {args.out}")
    return 0 if passed == len(checks) else 1


def build_parser():
    """Build the argparse parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="speech-signal-lab",
        description="Synthetic speech-signal lab: formant synthesis, MFCC from "
                    "scratch, prosody, and emotion-class classification.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn, help_text in [
        ("generate", cmd_generate, "generate and save the synthetic dataset"),
        ("extract", cmd_extract, "extract features from a saved dataset"),
        ("train", cmd_train, "train classifiers on saved features"),
        ("evaluate", cmd_evaluate, "evaluate classifiers, write evaluation.json"),
        ("report", cmd_report, "run experiment and write the report bundle"),
        ("validate", cmd_validate, "run hand-checkable validation checks"),
        ("demo", cmd_demo, "end-to-end demo with full report bundle"),
    ]:
        p = sub.add_parser(name, help=help_text)
        _add_common(p)
        p.set_defaults(func=fn)
    return parser


def main(argv=None):
    """CLI entry point; returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
