"""File IO helpers: text/JSON/CSV writing and dataset save/load."""

import csv
import json
import os

import numpy as np

from .dataset import Utterance


def ensure_dir(path):
    """Create a directory (and parents) if needed; returns the path."""
    os.makedirs(path, exist_ok=True)
    return path


def write_text(text, path):
    """Write text to ``path``, creating parent directories."""
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def _json_default(value):
    """Convert numpy scalar types to plain Python types for JSON."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def write_json(obj, path):
    """Write ``obj`` as indented JSON to ``path`` (numpy scalars converted)."""
    text = json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default)
    return write_text(text + "\n", path)


def write_features_csv(ids, labels, X, feature_names, path):
    """Write a feature matrix as CSV with id/label columns.

    Args:
        ids: Utterance ids, one per row.
        labels: Class labels, one per row.
        X: Feature matrix ``(n, d)``.
        feature_names: Column names for the feature block.
        path: Destination CSV path.

    Returns:
        The path written.
    """
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "label"] + list(feature_names))
        for uid, label, row in zip(ids, labels, X):
            writer.writerow([uid, label] + [f"{v:.6f}" for v in row])
    return path


def save_dataset(utterances, directory):
    """Save waveforms to ``dataset.npz`` and metadata to ``metadata.json``.

    Args:
        utterances: Utterances to save.
        directory: Destination directory (created if needed).

    Returns:
        ``(npz_path, json_path)``.
    """
    ensure_dir(directory)
    arrays = {u.uid: u.waveform for u in utterances}
    npz_path = os.path.join(directory, "dataset.npz")
    np.savez_compressed(npz_path, **arrays)
    metadata = [
        {"uid": u.uid, "label": u.label, "sample_rate": u.sample_rate, "params": u.params}
        for u in utterances
    ]
    json_path = write_json(metadata, os.path.join(directory, "metadata.json"))
    return npz_path, json_path


def load_dataset(directory):
    """Load a dataset saved by :func:`save_dataset`.

    Args:
        directory: Directory containing ``dataset.npz`` + ``metadata.json``.

    Returns:
        List of :class:`~speech_signal_lab.dataset.Utterance`.
    """
    with open(os.path.join(directory, "metadata.json"), encoding="utf-8") as fh:
        metadata = json.load(fh)
    arrays = np.load(os.path.join(directory, "dataset.npz"))
    return [
        Utterance(
            uid=m["uid"], label=m["label"], waveform=arrays[m["uid"]],
            sample_rate=m["sample_rate"], params=m["params"],
        )
        for m in metadata
    ]
