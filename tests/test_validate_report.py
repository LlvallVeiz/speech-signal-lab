"""Tests for validation checks, reports, SVG charts, and IO helpers."""

import os
import tempfile
import unittest

import numpy as np

from speech_signal_lab.config import DatasetConfig, ExperimentConfig
from speech_signal_lab.dataset import generate_dataset
from speech_signal_lab.io_utils import (
    load_dataset, save_dataset, write_features_csv, write_json, write_text,
)
from speech_signal_lab.mfcc import log_mel_spectrogram
from speech_signal_lab.pipeline import run_experiment
from speech_signal_lab.report import report_html, report_md, summary_table_md
from speech_signal_lab.svgplot import (
    bar_chart, confusion_matrix_svg, heatmap, line_chart, mel_spectrogram_svg,
)
from speech_signal_lab.validate import run_checks

SMALL = ExperimentConfig(dataset=DatasetConfig(n_per_class=6, seed=42))


class TestValidate(unittest.TestCase):
    def test_all_checks_pass(self):
        checks = run_checks()
        failures = [(n, d) for n, ok, d in checks if not ok]
        self.assertEqual(failures, [], f"failing checks: {failures}")
        self.assertGreaterEqual(len(checks), 15)

    def test_check_structure(self):
        for name, ok, detail in run_checks():
            self.assertIsInstance(name, str)
            self.assertIsInstance(ok, bool)
            self.assertIsInstance(detail, str)


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_experiment(SMALL)
        cls.checks = run_checks()

    def test_report_md_contents(self):
        md = report_md(self.result, self.checks)
        self.assertIn("Synthetic teaching lab", md)
        self.assertIn("k-NN", md)
        self.assertIn("confusion matrix", md.lower())
        self.assertIn(f"{len(self.checks)}/{len(self.checks)}", md)

    def test_report_html_contents(self):
        html = report_html(self.result, self.checks)
        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        self.assertIn("Synthetic teaching lab", html)

    def test_summary_table(self):
        table = summary_table_md(self.result)
        self.assertIn("nearest centroid", table)


class TestSVG(unittest.TestCase):
    def test_line_chart(self):
        svg = line_chart([("a", [1.0, 2.0, 3.0], "#000000")], title="T <x>")
        self.assertTrue(svg.startswith("<svg"))
        self.assertIn("T &lt;x&gt;", svg)
        self.assertTrue(svg.rstrip().endswith("</svg>"))

    def test_heatmap_annotated(self):
        svg = heatmap([[1, 2], [3, 4]], row_labels=["r1", "r2"],
                      col_labels=["c1", "c2"], annotate=True)
        self.assertIn(">4<", svg)
        self.assertIn("r2", svg)

    def test_confusion_svg(self):
        svg = confusion_matrix_svg([[5, 1], [0, 4]], ["neutral", "sad"])
        self.assertIn("neutral", svg)
        self.assertIn(">5<", svg)

    def test_mel_spectrogram_svg(self):
        utterances = generate_dataset(DatasetConfig(n_per_class=1, seed=1))
        log_mel = log_mel_spectrogram(utterances[0].waveform)
        svg = mel_spectrogram_svg(log_mel)
        self.assertTrue(svg.startswith("<svg"))

    def test_bar_chart(self):
        svg = bar_chart(["a", "b"], [0.5, 1.0], title="Bars")
        self.assertIn("Bars", svg)
        self.assertIn(">1.00<", svg)


class TestIO(unittest.TestCase):
    def test_dataset_roundtrip(self):
        utterances = generate_dataset(DatasetConfig(n_per_class=2, seed=8))
        with tempfile.TemporaryDirectory() as tmp:
            save_dataset(utterances, tmp)
            loaded = load_dataset(tmp)
        self.assertEqual([u.uid for u in loaded], [u.uid for u in utterances])
        for a, b in zip(utterances, loaded):
            self.assertTrue(np.array_equal(a.waveform, b.waveform))
            self.assertEqual(a.label, b.label)

    def test_write_json_and_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json({"a": 1, "b": np.bool_(True)}, os.path.join(tmp, "x.json"))
            self.assertTrue(os.path.exists(path))
            path = write_text("hello", os.path.join(tmp, "sub", "y.txt"))
            with open(path, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "hello")

    def test_write_features_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_features_csv(
                ["u1", "u2"], ["sad", "happy"], np.ones((2, 3)),
                ["f1", "f2", "f3"], os.path.join(tmp, "f.csv"))
            with open(path, encoding="utf-8") as fh:
                lines = fh.read().strip().splitlines()
        self.assertEqual(lines[0], "id,label,f1,f2,f3")
        self.assertEqual(len(lines), 3)


if __name__ == "__main__":
    unittest.main()
