"""Seeded synthetic dataset generation and stratified splitting."""

from dataclasses import dataclass, field

import numpy as np

from .config import DatasetConfig
from .constants import LABELS
from .synth import synthesize_utterance


@dataclass
class Utterance:
    """One synthetic utterance with its ground-truth synthesis parameters.

    Attributes:
        uid: Stable identifier, e.g. ``happy-007``.
        label: Emotion class label.
        waveform: Float64 samples in [-1, 1].
        sample_rate: Sampling rate in Hz.
        params: True synthesis parameters from
            :func:`speech_signal_lab.synth.synthesize_utterance`.
    """

    uid: str
    label: str
    waveform: np.ndarray
    sample_rate: int
    params: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        """Utterance duration in seconds."""
        return self.waveform.size / self.sample_rate


def utterance_seed(master_seed, label, index):
    """Derive a per-utterance seed so generation order cannot change audio.

    Args:
        master_seed: Dataset-level seed.
        label: Class label.
        index: Index within the class.

    Returns:
        Integer seed unique to (master_seed, label, index).
    """
    label_index = LABELS.index(label)
    return int(master_seed) * 100003 + label_index * 1009 + int(index)


def generate_dataset(cfg=None):
    """Generate a balanced, reproducible synthetic dataset.

    Args:
        cfg: :class:`~speech_signal_lab.config.DatasetConfig`; defaults to
            30 utterances per class with seed 42.

    Returns:
        List of :class:`Utterance`, grouped by label in canonical order.
    """
    cfg = cfg or DatasetConfig()
    utterances = []
    for label in LABELS:
        for i in range(cfg.n_per_class):
            rng = np.random.default_rng(utterance_seed(cfg.seed, label, i))
            waveform, params = synthesize_utterance(
                label, rng, noise_snr_db=cfg.noise_snr_db
            )
            utterances.append(
                Utterance(
                    uid=f"{label}-{i:03d}",
                    label=label,
                    waveform=waveform,
                    sample_rate=params["sample_rate"],
                    params=params,
                )
            )
    return utterances


def stratified_split(utterances, test_fraction=0.30, seed=42):
    """Split utterances into train/test sets, stratified by label.

    Args:
        utterances: All utterances.
        test_fraction: Fraction of each class assigned to the test set.
        seed: Seed for the per-class shuffles.

    Returns:
        ``(train, test)`` lists; disjoint, covering every utterance, with
        ``round(test_fraction * n_class)`` test items per class.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in LABELS:
        items = [u for u in utterances if u.label == label]
        order = rng.permutation(len(items))
        n_test = int(round(test_fraction * len(items)))
        test_idx = set(order[:n_test].tolist())
        for i, item in enumerate(items):
            (test if i in test_idx else train).append(item)
    return train, test


def dataset_summary(utterances):
    """Summarize a dataset: counts, durations, and true F0 per class.

    Args:
        utterances: Utterances to summarize.

    Returns:
        Dict with ``n_total`` and a ``per_class`` mapping of count, mean
        duration, and mean true F0.
    """
    per_class = {}
    for label in LABELS:
        items = [u for u in utterances if u.label == label]
        if not items:
            per_class[label] = {"count": 0, "mean_duration_s": 0.0, "mean_f0_hz": 0.0}
            continue
        per_class[label] = {
            "count": len(items),
            "mean_duration_s": float(np.mean([u.duration_s for u in items])),
            "mean_f0_hz": float(np.mean([u.params["f0_mean_hz"] for u in items])),
        }
    return {"n_total": len(utterances), "per_class": per_class}
