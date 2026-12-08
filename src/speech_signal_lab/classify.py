"""Classifiers implemented from scratch: standardization, k-NN, centroid.

k-NN follows Cover & Hart (1967); nearest-centroid is the simplest
prototype classifier and serves as an honest baseline. Both operate on
features standardized with training-set statistics only.
"""

import numpy as np

from .constants import LABELS


class Standardizer:
    """Z-score standardization fitted on training data.

    Attributes:
        mean_: Per-feature training mean (after :meth:`fit`).
        scale_: Per-feature training std, floored at 1e-12.
    """

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        """Fit per-feature mean/std on ``X``; returns ``self``."""
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.maximum(np.std(X, axis=0), 1e-12)
        return self

    def transform(self, X):
        """Standardize ``X`` with the fitted statistics."""
        if self.mean_ is None:
            raise ValueError("Standardizer is not fitted")
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def fit_transform(self, X):
        """Fit on ``X`` and return its standardized version."""
        return self.fit(X).transform(X)


class KNearestNeighbors:
    """k-nearest-neighbours classifier with Euclidean distance.

    Ties in the vote are broken toward the label whose nearest neighbour
    is closest, then by canonical label order, so predictions are
    deterministic.

    Args:
        k: Number of neighbours (>= 1).
    """

    def __init__(self, k=3):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = int(k)
        self.X_ = None
        self.y_ = None

    def fit(self, X, y):
        """Store the training set; returns ``self``."""
        self.X_ = np.asarray(X, dtype=np.float64)
        self.y_ = list(y)
        if len(self.y_) != self.X_.shape[0]:
            raise ValueError("X and y length mismatch")
        return self

    def predict(self, X):
        """Predict labels for each row of ``X``."""
        if self.X_ is None:
            raise ValueError("KNearestNeighbors is not fitted")
        X = np.asarray(X, dtype=np.float64)
        k = min(self.k, len(self.y_))
        predictions = []
        for row in X:
            distances = np.sqrt(np.sum((self.X_ - row) ** 2, axis=1))
            neighbours = np.argsort(distances, kind="stable")[:k]
            votes = {}
            best_dist = {}
            for idx in neighbours:
                label = self.y_[idx]
                votes[label] = votes.get(label, 0) + 1
                if label not in best_dist or distances[idx] < best_dist[label]:
                    best_dist[label] = float(distances[idx])
            winner = min(
                votes,
                key=lambda lab: (-votes[lab], best_dist[lab], LABELS.index(lab) if lab in LABELS else 99),
            )
            predictions.append(winner)
        return predictions


class NearestCentroid:
    """Nearest-centroid (prototype) classifier with Euclidean distance."""

    def __init__(self):
        self.centroids_ = None
        self.labels_ = None

    def fit(self, X, y):
        """Compute per-label centroids; returns ``self``."""
        X = np.asarray(X, dtype=np.float64)
        y = list(y)
        self.labels_ = [lab for lab in LABELS if lab in y] or sorted(set(y))
        self.centroids_ = np.vstack([
            np.mean(X[[i for i, lab in enumerate(y) if lab == label]], axis=0)
            for label in self.labels_
        ])
        return self

    def predict(self, X):
        """Predict the label of the closest centroid for each row of ``X``."""
        if self.centroids_ is None:
            raise ValueError("NearestCentroid is not fitted")
        X = np.asarray(X, dtype=np.float64)
        predictions = []
        for row in X:
            distances = np.sqrt(np.sum((self.centroids_ - row) ** 2, axis=1))
            predictions.append(self.labels_[int(np.argmin(distances))])
        return predictions


def confusion_matrix(y_true, y_pred, labels=LABELS):
    """Confusion matrix with rows = true label, columns = predicted label.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels (same length).
        labels: Label order for both axes.

    Returns:
        Integer array of shape ``(len(labels), len(labels))``; row sums
        equal the per-class true counts.
    """
    index = {lab: i for i, lab in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for true, pred in zip(y_true, y_pred):
        matrix[index[true], index[pred]] += 1
    return matrix


def accuracy(y_true, y_pred):
    """Fraction of correct predictions (0.0 for empty input)."""
    if len(y_true) == 0:
        return 0.0
    return float(np.mean([t == p for t, p in zip(y_true, y_pred)]))


def per_class_metrics(y_true, y_pred, labels=LABELS):
    """Per-class accuracy (recall), precision, and support.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        labels: Labels to report.

    Returns:
        Dict ``label -> {accuracy, precision, support, correct}`` where
        accuracy is recall (correct / support).
    """
    matrix = confusion_matrix(y_true, y_pred, labels)
    out = {}
    for i, label in enumerate(labels):
        support = int(np.sum(matrix[i]))
        correct = int(matrix[i, i])
        predicted = int(np.sum(matrix[:, i]))
        out[label] = {
            "accuracy": correct / support if support else 0.0,
            "precision": correct / predicted if predicted else 0.0,
            "support": support,
            "correct": correct,
        }
    return out


def evaluate_predictions(y_true, y_pred, labels=LABELS):
    """Bundle accuracy, per-class metrics, and the confusion matrix.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        labels: Label order.

    Returns:
        JSON-friendly dict with ``accuracy``, ``per_class``, and
        ``confusion_matrix`` (nested lists) plus ``labels``.
    """
    return {
        "accuracy": accuracy(y_true, y_pred),
        "per_class": per_class_metrics(y_true, y_pred, labels),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels).tolist(),
        "labels": list(labels),
        "n": len(y_true),
    }
