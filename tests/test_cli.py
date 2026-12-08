"""Tests for the CLI subcommands (run in a temp output directory)."""

import json
import os
import tempfile
import unittest

from speech_signal_lab.cli import main


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, "out")

    def tearDown(self):
        self.tmp.cleanup()

    def _args(self, command, **extra):
        args = [command, "--out", self.out, "--n-per-class", "5", "--seed", "42"]
        for key, value in extra.items():
            args += [f"--{key.replace('_', '-')}", str(value)]
        return args

    def test_validate(self):
        self.assertEqual(main(self._args("validate")), 0)
        with open(os.path.join(self.out, "validation.json"), encoding="utf-8") as fh:
            checks = json.load(fh)
        self.assertTrue(all(c["passed"] for c in checks))

    def test_generate_extract_train_evaluate(self):
        self.assertEqual(main(self._args("generate")), 0)
        self.assertTrue(os.path.exists(os.path.join(self.out, "dataset.npz")))
        self.assertTrue(os.path.exists(os.path.join(self.out, "metadata.json")))
        self.assertEqual(main(self._args("extract")), 0)
        self.assertTrue(os.path.exists(os.path.join(self.out, "features.csv")))
        self.assertEqual(main(self._args("train")), 0)
        self.assertEqual(main(self._args("evaluate")), 0)
        with open(os.path.join(self.out, "evaluation.json"), encoding="utf-8") as fh:
            evaluation = json.load(fh)
        self.assertIn("knn", evaluation)
        self.assertIn("centroid", evaluation)

    def test_demo_bundle(self):
        self.assertEqual(main(self._args("demo")), 0)
        for name in ("report.md", "report.html", "summary.json", "evaluation.json",
                     "validation.json", "dataset_summary.json", "features.csv",
                     "confusion_matrix_knn.svg", "confusion_matrix_centroid.svg",
                     "accuracy_by_class.svg", "f0_contours.svg",
                     "mel_spectrogram.svg", "waveform.svg"):
            self.assertTrue(os.path.exists(os.path.join(self.out, name)), name)

    def test_report(self):
        self.assertEqual(main(self._args("report")), 0)
        with open(os.path.join(self.out, "report.md"), encoding="utf-8") as fh:
            self.assertIn("speech-signal-lab", fh.read())


if __name__ == "__main__":
    unittest.main()
