"""Tests for standardization, k-NN, centroid, and evaluation metrics."""

import unittest

import numpy as np

from speech_signal_lab.classify import (
    KNearestNeighbors, NearestCentroid, Standardizer, accuracy,
    confusion_matrix, evaluate_predictions, per_class_metrics,
)
from speech_signal_lab.constants import LABELS


class TestStandardizer(unittest.TestCase):
    def test_zero_mean_unit_std(self):
        X = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])
        Z = Standardizer().fit_transform(X)
        self.assertTrue(np.allclose(np.mean(Z, axis=0), 0.0))
        self.assertTrue(np.allclose(np.std(Z, axis=0), 1.0))

    def test_constant_feature_safe(self):
        X = np.array([[2.0, 1.0], [2.0, 3.0]])
        Z = Standardizer().fit_transform(X)
        self.assertTrue(np.all(np.isfinite(Z)))

    def test_unfitted_raises(self):
        with self.assertRaises(ValueError):
            Standardizer().transform(np.ones((2, 2)))


class TestKNN(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[0.0, 0.0], [0.2, 0.0], [5.0, 5.0], [5.2, 5.0],
                           [0.0, 5.0], [0.2, 5.0]])
        self.y = ["neutral", "neutral", "angry", "angry", "sad", "sad"]

    def test_predicts_clusters(self):
        pred = KNearestNeighbors(k=1).fit(self.X, self.y).predict(
            np.array([[0.1, 0.1], [5.1, 4.9], [0.1, 5.1]]))
        self.assertEqual(pred, ["neutral", "angry", "sad"])

    def test_k3_majority(self):
        pred = KNearestNeighbors(k=3).fit(self.X, self.y).predict(np.array([[0.1, 0.0]]))
        self.assertEqual(pred, ["neutral"])

    def test_deterministic(self):
        knn = KNearestNeighbors(k=3).fit(self.X, self.y)
        self.assertEqual(knn.predict(self.X), knn.predict(self.X))

    def test_bad_k(self):
        with self.assertRaises(ValueError):
            KNearestNeighbors(k=0)

    def test_unfitted_raises(self):
        with self.assertRaises(ValueError):
            KNearestNeighbors(k=1).predict(self.X)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            KNearestNeighbors(k=1).fit(self.X, ["neutral"])


class TestCentroid(unittest.TestCase):
    def test_predicts_clusters(self):
        X = np.array([[0.0, 0.0], [0.4, 0.0], [6.0, 6.0], [6.4, 6.0]])
        y = ["neutral", "neutral", "happy", "happy"]
        pred = NearestCentroid().fit(X, y).predict(np.array([[0.2, 0.1], [6.2, 5.9]]))
        self.assertEqual(pred, ["neutral", "happy"])

    def test_unfitted_raises(self):
        with self.assertRaises(ValueError):
            NearestCentroid().predict(np.ones((1, 2)))


class TestMetrics(unittest.TestCase):
    def test_confusion_matrix_values(self):
        y_true = ["neutral", "neutral", "happy", "sad"]
        y_pred = ["neutral", "happy", "happy", "sad"]
        matrix = confusion_matrix(y_true, y_pred)
        self.assertEqual(matrix.shape, (4, 4))
        self.assertEqual(matrix[0].tolist(), [1, 1, 0, 0])
        self.assertEqual(matrix[1].tolist(), [0, 1, 0, 0])
        self.assertEqual(matrix[2].tolist(), [0, 0, 1, 0])
        self.assertEqual(matrix[3].tolist(), [0, 0, 0, 0])

    def test_confusion_row_sums(self):
        y_true = ["angry"] * 5 + ["sad"] * 3
        y_pred = ["angry"] * 4 + ["neutral"] + ["sad"] * 3
        matrix = confusion_matrix(y_true, y_pred)
        self.assertEqual(matrix.sum(axis=1).tolist(), [0, 0, 3, 5])

    def test_accuracy(self):
        self.assertAlmostEqual(accuracy(["a", "b", "c"], ["a", "x", "c"]), 2 / 3)
        self.assertEqual(accuracy([], []), 0.0)

    def test_per_class_metrics(self):
        y_true = ["neutral", "neutral", "happy", "happy"]
        y_pred = ["neutral", "happy", "happy", "happy"]
        metrics = per_class_metrics(y_true, y_pred)
        self.assertEqual(metrics["neutral"]["support"], 2)
        self.assertAlmostEqual(metrics["neutral"]["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["happy"]["precision"], 2 / 3)
        self.assertEqual(metrics["sad"]["support"], 0)
        self.assertEqual(metrics["sad"]["accuracy"], 0.0)

    def test_evaluate_predictions_bundle(self):
        result = evaluate_predictions(["neutral", "sad"], ["neutral", "angry"])
        self.assertEqual(result["labels"], list(LABELS))
        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertEqual(len(result["confusion_matrix"]), 4)


if __name__ == "__main__":
    unittest.main()
