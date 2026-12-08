"""Tests for F0 / energy / spectral prosody extraction."""

import unittest

import numpy as np

from speech_signal_lab.config import AudioConfig, ProsodyConfig
from speech_signal_lab.dsp import frame_signal, hamming_window, power_spectrum
from speech_signal_lab.prosody import (
    autocorrelation_f0, f0_track, frame_prosody, frame_rms, frame_zcr,
    spectral_centroid, summarize_f0,
)
from speech_signal_lab.synth import synthesize_tone, synthesize_vowel

SR = 16000


class TestProsody(unittest.TestCase):
    def test_rms_sine(self):
        tone = synthesize_tone(440.0, 0.25, SR, amplitude=0.8)
        rms = frame_rms(frame_signal(tone, 400, 160))
        self.assertAlmostEqual(float(np.mean(rms)), 0.8 / np.sqrt(2), delta=0.01)

    def test_rms_silence(self):
        rms = frame_rms(np.zeros((3, 100)))
        self.assertTrue(np.allclose(rms, 0.0))

    def test_zcr_sine(self):
        tone = synthesize_tone(1000.0, 0.25, SR)
        zcr = frame_zcr(frame_signal(tone, 400, 160))
        self.assertAlmostEqual(float(np.mean(zcr)), 2 * 1000 / SR, delta=0.01)

    def test_zcr_bounds(self):
        rng = np.random.default_rng(0)
        zcr = frame_zcr(rng.normal(size=(5, 400)))
        self.assertTrue(np.all(zcr >= 0) and np.all(zcr <= 1))

    def test_centroid_tone(self):
        tone = synthesize_tone(1000.0, 0.25, SR)
        frames = frame_signal(tone, 400, 160) * hamming_window(400)
        centroid = spectral_centroid(power_spectrum(frames, 512), SR, 512)
        self.assertAlmostEqual(float(np.mean(centroid)), 1000.0, delta=SR / 512)

    def test_centroid_higher_for_higher_tone(self):
        def centroid_of(freq):
            tone = synthesize_tone(freq, 0.25, SR)
            frames = frame_signal(tone, 400, 160) * hamming_window(400)
            return float(np.mean(spectral_centroid(power_spectrum(frames, 512), SR, 512)))
        self.assertLess(centroid_of(500.0), centroid_of(2000.0))

    def test_autocorr_f0_pure_tone(self):
        tone = synthesize_tone(150.0, 0.1, SR)
        frame = tone[:400]
        f0, strength = autocorrelation_f0(frame, SR)
        self.assertAlmostEqual(f0, 150.0, delta=3.0)
        self.assertGreater(strength, 0.5)

    def test_autocorr_silence(self):
        f0, strength = autocorrelation_f0(np.zeros(400), SR)
        self.assertEqual(f0, 0.0)
        self.assertEqual(strength, 0.0)

    def test_f0_recovery_vowel_120(self):
        vowel = synthesize_vowel(120.0, "a", 0.5, SR)
        times, f0, voiced = f0_track(vowel, AudioConfig(), ProsodyConfig())
        stats = summarize_f0(times, f0, voiced)
        self.assertLess(abs(stats["mean"] - 120.0) / 120.0, 0.03)
        self.assertGreater(stats["voiced_fraction"], 0.9)

    def test_f0_recovery_vowel_200(self):
        vowel = synthesize_vowel(200.0, "o", 0.5, SR)
        times, f0, voiced = f0_track(vowel, AudioConfig(), ProsodyConfig())
        stats = summarize_f0(times, f0, voiced)
        self.assertLess(abs(stats["mean"] - 200.0) / 200.0, 0.03)

    def test_summarize_unvoiced(self):
        stats = summarize_f0(np.array([0.0, 0.1]), np.array([0.0, 0.0]),
                             np.array([False, False]))
        self.assertEqual(stats["mean"], 0.0)
        self.assertEqual(stats["voiced_fraction"], 0.0)

    def test_summarize_slope(self):
        times = np.linspace(0, 1, 11)
        f0 = 100.0 + 50.0 * times
        stats = summarize_f0(times, f0, np.ones(11, dtype=bool))
        self.assertAlmostEqual(stats["slope"], 50.0, delta=1e-6)
        self.assertAlmostEqual(stats["range"], 50.0, delta=1e-6)

    def test_frame_prosody_consistent_lengths(self):
        vowel = synthesize_vowel(130.0, "e", 0.4, SR)
        prosody = frame_prosody(vowel, AudioConfig(), ProsodyConfig())
        n = len(prosody["times"])
        for key in ("f0", "voiced", "rms", "zcr", "centroid"):
            self.assertEqual(len(prosody[key]), n)


if __name__ == "__main__":
    unittest.main()
