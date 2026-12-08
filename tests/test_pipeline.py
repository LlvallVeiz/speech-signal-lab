"""Tests for feature extraction and the end-to-end pipeline."""

import unittest

import numpy as np

from speech_signal_lab.config import DatasetConfig, ExperimentConfig
from speech_signal_lab.dataset import generate_dataset
from speech_signal_lab.features import extract_dataset, extract_features, feature_names
from speech_signal_lab.pipeline import run_experiment

SMALL = ExperimentConfig(dataset=DatasetConfig(n_per_class=8, seed=42))


class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.utterances = generate_dataset(DatasetConfig(n_per_class=2, seed=5))

    def test_feature_names_length(self):
        names = feature_names(SMALL)
        self.assertEqual(len(names), 3 * 13 + 13)
        self.assertEqual(len(set(names)), len(names))

    def test_extract_features_vector(self):
        vector, details = extract_features(self.utterances[0], SMALL)
        self.assertEqual(vector.shape, (len(feature_names(SMALL)),))
        self.assertTrue(np.all(np.isfinite(vector)))
        self.assertGreater(details["n_frames"], 0)
        self.assertGreater(details["true_f0_mean_hz"], 0)

    def test_extract_dataset_shapes(self):
        X, y, ids, details = extract_dataset(self.utterances, SMALL)
        self.assertEqual(X.shape, (len(self.utterances), len(feature_names(SMALL))))
        self.assertEqual(len(y), len(self.utterances))
        self.assertEqual(len(ids), len(self.utterances))
        self.assertEqual(len(details), len(self.utterances))


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_experiment(SMALL)

    def test_split_sizes(self):
        # 8 per class x 4 classes, 30% test -> round(2.4) = 2 per class.
        self.assertEqual(len(self.result.test_ids), 8)
        self.assertEqual(len(self.result.train_ids), 24)

    def test_evaluations_present(self):
        for name in ("knn", "centroid"):
            ev = self.result.evaluations[name]
            self.assertEqual(ev["n"], 8)
            self.assertGreaterEqual(ev["accuracy"], 0.0)
            self.assertLessEqual(ev["accuracy"], 1.0)
            self.assertEqual(len(self.result.predictions[name]), 8)

    def test_confusion_totals(self):
        for name in ("knn", "centroid"):
            matrix = np.array(self.result.evaluations[name]["confusion_matrix"])
            self.assertEqual(int(matrix.sum()), 8)
            self.assertEqual(matrix.sum(axis=1).tolist(), [2, 2, 2, 2])

    def test_f0_errors_recorded(self):
        self.assertEqual(len(self.result.f0_errors), 32)
        self.assertLess(self.result.mean_f0_error, 0.10)
        self.assertGreaterEqual(self.result.max_f0_error, self.result.mean_f0_error)

    def test_summary_json_friendly(self):
        summary = self.result.to_summary()
        self.assertEqual(summary["n_features"], len(feature_names(SMALL)))
        self.assertEqual(summary["dataset"]["n_total"], 32)

    def test_reproducible(self):
        again = run_experiment(SMALL)
        self.assertEqual(self.result.predictions, again.predictions)
        self.assertEqual(self.result.evaluations["knn"]["accuracy"],
                         again.evaluations["knn"]["accuracy"])


if __name__ == "__main__":
    unittest.main()
