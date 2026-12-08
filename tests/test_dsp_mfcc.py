"""Tests for DSP primitives and the MFCC pipeline."""

import unittest

import numpy as np

from speech_signal_lab.config import AudioConfig, MFCCConfig
from speech_signal_lab.dsp import (
    dct_ii_matrix, frame_signal, hamming_window, hz_to_mel, mel_filterbank,
    mel_to_hz, power_spectrum, pre_emphasis,
)
from speech_signal_lab.mfcc import (
    compute_delta, compute_mfcc, log_mel_spectrogram, mfcc_with_delta,
)
from speech_signal_lab.synth import synthesize_tone, synthesize_vowel

SR = 16000


class TestDSP(unittest.TestCase):
    def test_mel_anchor(self):
        self.assertAlmostEqual(float(hz_to_mel(1000.0)), 1000.0, delta=1.0)

    def test_mel_zero(self):
        self.assertEqual(float(hz_to_mel(0.0)), 0.0)

    def test_mel_roundtrip(self):
        freqs = np.array([50.0, 300.0, 1000.0, 5000.0])
        self.assertTrue(np.allclose(mel_to_hz(hz_to_mel(freqs)), freqs, atol=1e-6))

    def test_mel_monotonic(self):
        freqs = np.linspace(0, 8000, 50)
        self.assertTrue(np.all(np.diff(hz_to_mel(freqs)) > 0))

    def test_pre_emphasis_values(self):
        y = pre_emphasis(np.array([1.0, 2.0, 3.0]), 0.5)
        self.assertTrue(np.allclose(y, [1.0, 1.5, 2.0]))

    def test_pre_emphasis_empty(self):
        self.assertEqual(pre_emphasis(np.array([])).size, 0)

    def test_framing_short_signal(self):
        frames = frame_signal(np.ones(100), 400, 160)
        self.assertEqual(frames.shape, (1, 400))
        self.assertTrue(np.all(frames[0, :100] == 1.0))
        self.assertTrue(np.all(frames[0, 100:] == 0.0))

    def test_framing_bad_params(self):
        with self.assertRaises(ValueError):
            frame_signal(np.ones(10), 0, 160)

    def test_hamming(self):
        w = hamming_window(101)
        self.assertAlmostEqual(float(w[0]), 0.08, places=10)
        self.assertAlmostEqual(float(w[50]), 1.0, places=10)
        self.assertEqual(hamming_window(1).tolist(), [1.0])
        with self.assertRaises(ValueError):
            hamming_window(0)

    def test_power_spectrum_peak_bin(self):
        tone = synthesize_tone(1000.0, duration_s=0.25, sample_rate=SR)
        frames = frame_signal(tone, 400, 160) * hamming_window(400)
        power = power_spectrum(frames, 512)
        peak_bin = int(np.argmax(np.mean(power, axis=0)))
        self.assertEqual(peak_bin, round(1000.0 * 512 / SR))

    def test_filterbank_shape_and_peaks(self):
        bank = mel_filterbank(26, 512, SR)
        self.assertEqual(bank.shape, (26, 257))
        self.assertTrue(np.allclose(np.max(bank, axis=1), 1.0))
        self.assertTrue(np.all(bank >= 0))

    def test_filterbank_custom_range(self):
        bank = mel_filterbank(10, 512, SR, fmin_hz=300.0, fmax_hz=4000.0)
        self.assertEqual(bank.shape, (10, 257))
        # No energy below 300 Hz bin.
        self.assertTrue(np.all(bank[:, :9] == 0.0))

    def test_dct_orthonormal(self):
        dct = dct_ii_matrix(26, 26)
        self.assertTrue(np.allclose(dct @ dct.T, np.eye(26), atol=1e-12))

    def test_dct_constant(self):
        coeffs = dct_ii_matrix(13, 26) @ np.ones(26)
        self.assertTrue(np.allclose(coeffs[1:], 0.0, atol=1e-12))
        self.assertGreater(coeffs[0], 0)

    def test_dct_bad_size(self):
        with self.assertRaises(ValueError):
            dct_ii_matrix(30, 26)


class TestMFCC(unittest.TestCase):
    def setUp(self):
        self.audio = AudioConfig()
        self.mfcc = MFCCConfig()
        self.vowel = synthesize_vowel(140.0, "a", duration_s=0.5, sample_rate=SR)

    def test_log_mel_shape(self):
        log_mel = log_mel_spectrogram(self.vowel, self.audio, self.mfcc)
        self.assertEqual(log_mel.shape[1], 26)
        self.assertTrue(np.all(np.isfinite(log_mel)))

    def test_mfcc_shape(self):
        mfcc = compute_mfcc(self.vowel, self.audio, self.mfcc)
        self.assertEqual(mfcc.shape[1], 13)
        frames = frame_signal(self.vowel, self.audio.frame_len, self.audio.hop_len)
        self.assertEqual(mfcc.shape[0], frames.shape[0])

    def test_mfcc_empty(self):
        mfcc = compute_mfcc(np.array([]), self.audio, self.mfcc)
        self.assertEqual(mfcc.shape, (0, 13))

    def test_mfcc_tone_stable(self):
        tone = synthesize_tone(1000.0, duration_s=0.5, sample_rate=SR)
        mfcc = compute_mfcc(tone, self.audio, self.mfcc)
        self.assertLess(float(np.max(np.std(mfcc[5:-5], axis=0))), 0.5)

    def test_mfcc_differs_between_vowels(self):
        a = compute_mfcc(synthesize_vowel(140.0, "a", 0.5, SR), self.audio, self.mfcc)
        i = compute_mfcc(synthesize_vowel(140.0, "i", 0.5, SR), self.audio, self.mfcc)
        distance = float(np.linalg.norm(np.mean(a, axis=0) - np.mean(i, axis=0)))
        self.assertGreater(distance, 1.0)

    def test_delta_constant_zero(self):
        delta = compute_delta(np.ones((10, 4)), window=2)
        self.assertTrue(np.allclose(delta, 0.0))

    def test_delta_linear_ramp(self):
        ramp = np.arange(10, dtype=float)[:, None]
        delta = compute_delta(ramp, window=1)
        # Interior frames of a unit ramp have delta 1.
        self.assertTrue(np.allclose(delta[1:-1], 1.0))

    def test_delta_bad_window(self):
        with self.assertRaises(ValueError):
            compute_delta(np.ones((3, 2)), window=0)

    def test_mfcc_with_delta_shape(self):
        both = mfcc_with_delta(self.vowel, self.audio, self.mfcc)
        self.assertEqual(both.shape[1], 26)


if __name__ == "__main__":
    unittest.main()
