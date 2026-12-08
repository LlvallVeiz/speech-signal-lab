"""Per-utterance feature vectors from MFCC + prosody statistics.

Each utterance becomes one fixed-length vector: MFCC means and standard
deviations, mean absolute deltas, F0 statistics, energy/ZCR/centroid
statistics, and duration. Feature names are stable and exported alongside
the matrix so reports and CSVs stay interpretable.
"""

import numpy as np

from .config import ExperimentConfig
from .mfcc import compute_delta, compute_mfcc
from .prosody import frame_prosody, summarize_f0

PROSODY_NAMES = (
    "f0_mean", "f0_std", "f0_min", "f0_max", "f0_range", "f0_slope",
    "voiced_fraction", "rms_mean", "rms_std", "zcr_mean",
    "centroid_mean", "centroid_std", "duration_s",
)


def feature_names(cfg=None):
    """Return the ordered feature names for a configuration.

    Args:
        cfg: :class:`~speech_signal_lab.config.ExperimentConfig`.

    Returns:
        List of ``3 * n_mfcc + len(PROSODY_NAMES)`` names.
    """
    cfg = cfg or ExperimentConfig()
    names = [f"mfcc{i}_mean" for i in range(cfg.mfcc.n_mfcc)]
    names += [f"mfcc{i}_std" for i in range(cfg.mfcc.n_mfcc)]
    names += [f"dmfcc{i}_absmean" for i in range(cfg.mfcc.n_mfcc)]
    names += list(PROSODY_NAMES)
    return names


def extract_features(utterance, cfg=None):
    """Extract the feature vector for one utterance.

    Args:
        utterance: :class:`~speech_signal_lab.dataset.Utterance`.
        cfg: Experiment configuration.

    Returns:
        ``(vector, details)`` where ``vector`` is a float64 array matching
        :func:`feature_names` and ``details`` carries the F0 summary and
        frame counts for reporting/diagnostics.
    """
    cfg = cfg or ExperimentConfig()
    waveform = utterance.waveform
    mfcc = compute_mfcc(waveform, cfg.audio, cfg.mfcc)
    delta = compute_delta(mfcc, cfg.mfcc.delta_window)
    prosody = frame_prosody(waveform, cfg.audio, cfg.prosody, n_fft=cfg.mfcc.n_fft)
    f0_stats = summarize_f0(prosody["times"], prosody["f0"], prosody["voiced"])

    parts = [
        np.mean(mfcc, axis=0),
        np.std(mfcc, axis=0),
        np.mean(np.abs(delta), axis=0),
        np.array([
            f0_stats["mean"], f0_stats["std"], f0_stats["min"], f0_stats["max"],
            f0_stats["range"], f0_stats["slope"], f0_stats["voiced_fraction"],
            float(np.mean(prosody["rms"])), float(np.std(prosody["rms"])),
            float(np.mean(prosody["zcr"])),
            float(np.mean(prosody["centroid"])), float(np.std(prosody["centroid"])),
            utterance.duration_s,
        ], dtype=np.float64),
    ]
    vector = np.concatenate(parts)
    details = {
        "f0": f0_stats,
        "n_frames": int(mfcc.shape[0]),
        "true_f0_mean_hz": float(utterance.params.get("f0_mean_hz", 0.0)),
    }
    return vector, details


def extract_dataset(utterances, cfg=None):
    """Extract feature matrices for a list of utterances.

    Args:
        utterances: Utterances to process, in order.
        cfg: Experiment configuration.

    Returns:
        ``(X, y, ids, details)``: feature matrix ``(n, d)``, label list,
        utterance-id list, and per-utterance detail dicts.
    """
    cfg = cfg or ExperimentConfig()
    vectors, labels, ids, details = [], [], [], []
    for utterance in utterances:
        vector, detail = extract_features(utterance, cfg)
        vectors.append(vector)
        labels.append(utterance.label)
        ids.append(utterance.uid)
        details.append(detail)
    X = np.vstack(vectors) if vectors else np.zeros((0, len(feature_names(cfg))))
    return X, labels, ids, details
