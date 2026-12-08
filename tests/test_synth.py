"""Tests for formant synthesis and dataset generation."""

import unittest

import numpy as np

from speech_signal_lab.constants import EMOTION_PROFILES, LABELS, VOWELS
from speech_signal_lab.dataset import (
    dataset_summary, generate_dataset, stratified_split, utterance_seed,
)
from speech_signal_lab.config import DatasetConfig
from speech_signal_lab.synth import (
    apply_formants, f0_track, glottal_source, resonator_impulse_response,
    synthesize_tone, synthesize_utterance, synthesize_vowel,
)

SR = 16000


class TestSynth(unittest.TestCase):
    def test_utterance_shape_and_peak(self):
        rng = np.random.default_rng(0)
        waveform, params = synthesize_utterance("happy", rng, noise_snr_db=None)
        self.assertEqual(waveform.size, int(round(params["duration_s"] * SR)))
        self.assertAlmostEqual(float(np.max(np.abs(waveform))), 0.70, places=6)
        self.assertEqual(params["label"], "happy")

    def test_utterance_reproducible(self):
        a, _ = synthesize_utterance("sad", np.random.default_rng(5))
        b, _ = synthesize_utterance("sad", np.random.default_rng(5))
        self.assertTrue(np.array_equal(a, b))

    def test_unknown_label_raises(self):
        with self.assertRaises(ValueError):
            synthesize_utterance("bored", np.random.default_rng(0))

    def test_params_ground_truth_consistent(self):
        _, params = synthesize_utterance("neutral", np.random.default_rng(1))
        self.assertLessEqual(params["f0_min_hz"], params["f0_mean_hz"])
        self.assertLessEqual(params["f0_mean_hz"], params["f0_max_hz"])
        profile = EMOTION_PROFILES["neutral"]
        self.assertGreaterEqual(len(params["vowels"]), profile.n_vowels[0])
        self.assertLessEqual(len(params["vowels"]), profile.n_vowels[1])
        for v in params["vowels"]:
            self.assertIn(v, VOWELS)

    def test_f0_track_trend_direction(self):
        rng = np.random.default_rng(2)
        happy, _ = f0_track(EMOTION_PROFILES["happy"], SR, SR, rng)
        sad, _ = f0_track(EMOTION_PROFILES["sad"], SR, SR, rng)
        self.assertGreater(np.mean(happy[-SR // 4:]), np.mean(happy[:SR // 4]))
        self.assertLess(np.mean(sad[-SR // 4:]), np.mean(sad[:SR // 4]))

    def test_glottal_source_normalized(self):
        track = np.full(SR // 2, 120.0)
        source = glottal_source(track, SR)
        self.assertAlmostEqual(float(np.max(np.abs(source))), 1.0, places=6)
        self.assertEqual(source.size, SR // 2)

    def test_resonator_response_decays(self):
        h = resonator_impulse_response(730.0, 80.0, SR)
        self.assertGreater(h.size, 10)
        self.assertLess(abs(h[-1]), 0.01 * np.max(np.abs(h)))

    def test_apply_formants_preserves_length(self):
        segment = glottal_source(np.full(4000, 120.0), SR)
        out = apply_formants(segment, VOWELS["a"], SR)
        self.assertEqual(out.size, segment.size)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_synthesize_vowel_peak(self):
        vowel = synthesize_vowel(120.0, "i", duration_s=0.25)
        self.assertAlmostEqual(float(np.max(np.abs(vowel))), 0.8, places=6)

    def test_synthesize_vowel_unknown(self):
        with self.assertRaises(ValueError):
            synthesize_vowel(120.0, "y")

    def test_synthesize_tone(self):
        tone = synthesize_tone(1000.0, duration_s=0.1, amplitude=0.5)
        self.assertEqual(tone.size, 1600)
        self.assertAlmostEqual(float(np.max(tone)), 0.5, places=2)

    def test_emotion_energy_ordering(self):
        # Angry is the loudest synthetic profile, sad the quietest.
        self.assertGreater(EMOTION_PROFILES["angry"].energy,
                           EMOTION_PROFILES["happy"].energy)
        self.assertLess(EMOTION_PROFILES["sad"].energy,
                        EMOTION_PROFILES["neutral"].energy)


class TestDataset(unittest.TestCase):
    def test_generate_balanced(self):
        utterances = generate_dataset(DatasetConfig(n_per_class=3, seed=11))
        self.assertEqual(len(utterances), 12)
        summary = dataset_summary(utterances)
        for label in LABELS:
            self.assertEqual(summary["per_class"][label]["count"], 3)

    def test_uids_unique(self):
        utterances = generate_dataset(DatasetConfig(n_per_class=4, seed=11))
        self.assertEqual(len({u.uid for u in utterances}), len(utterances))

    def test_utterance_seed_unique(self):
        seeds = {utterance_seed(42, lab, i) for lab in LABELS for i in range(5)}
        self.assertEqual(len(seeds), 20)

    def test_split_disjoint_complete_stratified(self):
        utterances = generate_dataset(DatasetConfig(n_per_class=10, seed=3))
        train, test = stratified_split(utterances, 0.3, seed=3)
        self.assertEqual(len(train) + len(test), len(utterances))
        self.assertFalse({u.uid for u in train} & {u.uid for u in test})
        for label in LABELS:
            self.assertEqual(sum(1 for u in test if u.label == label), 3)

    def test_split_reproducible(self):
        utterances = generate_dataset(DatasetConfig(n_per_class=5, seed=3))
        _, test_a = stratified_split(utterances, 0.4, seed=9)
        _, test_b = stratified_split(utterances, 0.4, seed=9)
        self.assertEqual([u.uid for u in test_a], [u.uid for u in test_b])

    def test_split_bad_fraction(self):
        with self.assertRaises(ValueError):
            stratified_split([], 1.5)


if __name__ == "__main__":
    unittest.main()
