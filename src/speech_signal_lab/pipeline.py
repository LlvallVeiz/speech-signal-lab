"""End-to-end experiment: generate -> extract -> split -> train -> evaluate."""

from dataclasses import dataclass

import numpy as np

from .classify import KNearestNeighbors, NearestCentroid, Standardizer, evaluate_predictions
from .config import ExperimentConfig
from .dataset import dataset_summary, generate_dataset, stratified_split
from .features import extract_dataset, feature_names


@dataclass
class ExperimentResult:
    """Everything one end-to-end run produces.

    Attributes:
        config: Configuration used.
        summary: Dataset summary dict.
        feature_names: Ordered feature names.
        train_ids: Training utterance ids.
        test_ids: Test utterance ids.
        y_test: True test labels.
        evaluations: ``{"knn": ..., "centroid": ...}`` evaluation dicts.
        predictions: ``{"knn": [...], "centroid": [...]}`` test predictions.
        f0_errors: Per-utterance relative F0-mean errors (estimated vs true)
            over all utterances, for the F0-recovery statistic.
        X_test: Standardized test feature matrix (for reporting).
    """

    config: ExperimentConfig
    summary: dict
    feature_names: list
    train_ids: list
    test_ids: list
    y_test: list
    evaluations: dict
    predictions: dict
    f0_errors: list
    X_test: np.ndarray

    @property
    def mean_f0_error(self) -> float:
        """Mean absolute relative F0 error across utterances (0 if none)."""
        return float(np.mean(self.f0_errors)) if self.f0_errors else 0.0

    @property
    def max_f0_error(self) -> float:
        """Worst absolute relative F0 error across utterances (0 if none)."""
        return float(np.max(self.f0_errors)) if self.f0_errors else 0.0

    def to_summary(self):
        """Return a JSON-friendly headline summary of the run."""
        return {
            "dataset": self.summary,
            "n_features": len(self.feature_names),
            "n_train": len(self.train_ids),
            "n_test": len(self.test_ids),
            "knn_accuracy": self.evaluations["knn"]["accuracy"],
            "centroid_accuracy": self.evaluations["centroid"]["accuracy"],
            "mean_f0_rel_error": self.mean_f0_error,
            "max_f0_rel_error": self.max_f0_error,
        }


def _f0_relative_errors(details):
    """Relative |estimated - true| / true F0-mean errors from feature details."""
    errors = []
    for detail in details:
        true_f0 = detail["true_f0_mean_hz"]
        estimated = detail["f0"]["mean"]
        if true_f0 > 0 and estimated > 0:
            errors.append(abs(estimated - true_f0) / true_f0)
    return errors


def run_experiment(cfg=None, utterances=None):
    """Run the full pipeline and return an :class:`ExperimentResult`.

    Args:
        cfg: Experiment configuration (defaults: seed 42, 30/class, k=3).
        utterances: Pre-generated utterances; generated from ``cfg`` when
            omitted.

    Returns:
        The experiment result with both classifiers evaluated on the
        held-out stratified test split. Accuracies are reported exactly as
        measured on this synthetic data — no tuning is hidden.
    """
    cfg = cfg or ExperimentConfig()
    if utterances is None:
        utterances = generate_dataset(cfg.dataset)
    train, test = stratified_split(
        utterances, cfg.dataset.test_fraction, seed=cfg.dataset.seed
    )
    X_train, y_train, train_ids, train_details = extract_dataset(train, cfg)
    X_test, y_test, test_ids, test_details = extract_dataset(test, cfg)

    standardizer = Standardizer()
    X_train_s = standardizer.fit_transform(X_train)
    X_test_s = standardizer.transform(X_test)

    knn = KNearestNeighbors(k=cfg.knn_k).fit(X_train_s, y_train)
    centroid = NearestCentroid().fit(X_train_s, y_train)
    predictions = {
        "knn": knn.predict(X_test_s),
        "centroid": centroid.predict(X_test_s),
    }
    evaluations = {
        name: evaluate_predictions(y_test, preds)
        for name, preds in predictions.items()
    }
    return ExperimentResult(
        config=cfg,
        summary=dataset_summary(utterances),
        feature_names=feature_names(cfg),
        train_ids=train_ids,
        test_ids=test_ids,
        y_test=list(y_test),
        evaluations=evaluations,
        predictions=predictions,
        f0_errors=_f0_relative_errors(train_details + test_details),
        X_test=X_test_s,
    )
