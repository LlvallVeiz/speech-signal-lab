"""Hand-checkable numerical validation of the whole pipeline.

Each check compares the implementation against a value that can be derived
by hand or from the synthesis ground truth (mel scale anchor, DCT of a
constant, F0 recovery on steady vowels, confusion-matrix bookkeeping,
seed reproducibility). Checks return ``(name, passed, detail)`` triples;
nothing here is tuned to pass — tolerances are stated in the details.
"""

import numpy as np

from .classify import KNearestNeighbors, confusion_matrix
from .config import AudioConfig, DatasetConfig, MFCCConfig, ProsodyConfig
from .dataset import generate_dataset, stratified_split
from .dsp import (
    dct_ii_matrix, frame_signal, hamming_window, hz_to_mel, mel_filterbank,
    mel_to_hz, power_spectrum, pre_emphasis,
)
from .mfcc import compute_delta, compute_mfcc
from .prosody import frame_rms, frame_zcr, f0_track, spectral_centroid, summarize_f0
from .synth import synthesize_tone, synthesize_vowel

SR = 16000


def _check_mel_anchor():
    value = float(hz_to_mel(1000.0))
    return ("mel(1000 Hz) ~= 1000 mel (HTK formula)", abs(value - 1000.0) < 1.0,
            f"mel(1000) = {value:.2f}")


def _check_mel_roundtrip():
    freqs = np.array([0.0, 100.0, 500.0, 1000.0, 4000.0, 8000.0])
    back = mel_to_hz(hz_to_mel(freqs))
    err = float(np.max(np.abs(back - freqs)))
    return ("mel -> Hz roundtrip is exact", err < 1e-6, f"max abs error = {err:.2e} Hz")


def _check_filterbank():
    bank = mel_filterbank(26, 512, SR)
    peaks = np.max(bank, axis=1)
    centres = np.argmax(bank, axis=1)
    ok = bool(np.all(bank >= 0) and np.allclose(peaks, 1.0) and np.all(np.diff(centres) > 0))
    return ("mel filterbank: non-negative, peak 1.0, centres increasing", ok,
            f"shape={bank.shape}, centre bins {centres[0]}..{centres[-1]}")


def _check_hamming():
    w = hamming_window(400)
    ok = abs(w[0] - 0.08) < 1e-12 and abs(w[-1] - 0.08) < 1e-12 and abs(np.max(w) - 1.0) < 1e-3
    return ("Hamming endpoints 0.08, centre ~1.0", bool(ok),
            f"w[0]={w[0]:.4f}, max={np.max(w):.4f}")


def _check_pre_emphasis():
    y = pre_emphasis(np.ones(5), 0.97)
    expected = np.array([1.0, 0.03, 0.03, 0.03, 0.03])
    ok = bool(np.allclose(y, expected))
    return ("pre-emphasis of constant signal", ok, f"y={np.round(y, 4).tolist()}")


def _check_framing():
    frames = frame_signal(np.zeros(16000), 400, 160)
    expected = 1 + int(np.ceil((16000 - 400) / 160))
    return ("framing count formula", frames.shape == (expected, 400),
            f"frames={frames.shape[0]}, expected={expected}")


def _check_dct_constant():
    dct = dct_ii_matrix(13, 26)
    coeffs = dct @ np.ones(26)
    ok = bool(np.allclose(coeffs[1:], 0.0, atol=1e-12) and coeffs[0] > 0)
    return ("DCT-II of constant vector: only c0 non-zero", ok,
            f"c0={coeffs[0]:.4f}, max|c1..|={np.max(np.abs(coeffs[1:])):.2e}")


def _check_dct_orthonormal():
    dct = dct_ii_matrix(26, 26)
    err = float(np.max(np.abs(dct @ dct.T - np.eye(26))))
    return ("DCT-II matrix is orthonormal", err < 1e-12, f"max deviation = {err:.2e}")


def _check_delta_constant():
    delta = compute_delta(np.tile(np.arange(13, dtype=float), (20, 1)), window=2)
    err = float(np.max(np.abs(delta)))
    return ("delta of constant MFCC sequence is zero", err < 1e-12, f"max |delta| = {err:.2e}")


def _check_mfcc_tone_stability():
    tone = synthesize_tone(1000.0, duration_s=0.5, sample_rate=SR)
    mfcc = compute_mfcc(tone, AudioConfig(), MFCCConfig())
    finite = bool(np.all(np.isfinite(mfcc)))
    spread = float(np.max(np.std(mfcc[5:-5], axis=0)))
    return ("MFCC of steady 1000 Hz tone is finite and stable", finite and spread < 0.5,
            f"frames={mfcc.shape[0]}, max per-coeff std (middle frames) = {spread:.4f}")


def _check_f0_recovery(freq):
    vowel = synthesize_vowel(freq, "a", duration_s=0.5, sample_rate=SR)
    times, f0, voiced = f0_track(vowel, AudioConfig(), ProsodyConfig())
    stats = summarize_f0(times, f0, voiced)
    rel = abs(stats["mean"] - freq) / freq
    return (f"F0 recovery at {freq:.0f} Hz within 3%", rel < 0.03,
            f"estimated mean = {stats['mean']:.2f} Hz, rel. error = {rel:.4f}, "
            f"voiced = {stats['voiced_fraction']:.2f}")


def _check_rms_sine():
    tone = synthesize_tone(440.0, duration_s=0.25, sample_rate=SR, amplitude=0.8)
    frames = frame_signal(tone, 400, 160)
    rms = float(np.mean(frame_rms(frames)))
    expected = 0.8 / np.sqrt(2.0)
    return ("RMS of sine = A/sqrt(2)", abs(rms - expected) < 0.01,
            f"rms={rms:.4f}, expected={expected:.4f}")


def _check_zcr_sine():
    tone = synthesize_tone(1000.0, duration_s=0.25, sample_rate=SR)
    frames = frame_signal(tone, 400, 160)
    zcr = float(np.mean(frame_zcr(frames)))
    expected = 2.0 * 1000.0 / SR
    return ("ZCR of 1000 Hz sine ~= 2f/fs", abs(zcr - expected) < 0.01,
            f"zcr={zcr:.4f}, expected~{expected:.4f}")


def _check_centroid_tone():
    tone = synthesize_tone(1000.0, duration_s=0.25, sample_rate=SR)
    frames = frame_signal(tone, 400, 160) * hamming_window(400)
    power = power_spectrum(frames, 512)
    centroid = float(np.mean(spectral_centroid(power, SR, 512)))
    bin_hz = SR / 512
    return ("spectral centroid of 1000 Hz tone within one FFT bin",
            abs(centroid - 1000.0) <= bin_hz,
            f"centroid={centroid:.1f} Hz, bin={bin_hz:.1f} Hz")


def _check_confusion_bookkeeping():
    y_true = ["neutral"] * 3 + ["happy"] * 2 + ["sad"] + ["angry"] * 4
    y_pred = ["neutral", "happy", "neutral", "happy", "sad", "sad", "angry", "angry", "neutral", "angry"]
    matrix = confusion_matrix(y_true, y_pred)
    row_sums = matrix.sum(axis=1).tolist()
    ok = row_sums == [3, 2, 1, 4] and int(matrix.sum()) == len(y_true)
    return ("confusion matrix row sums = class counts", ok, f"row sums={row_sums}")


def _check_knn_separable():
    X = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
    y = ["neutral", "neutral", "angry", "angry"]
    pred = KNearestNeighbors(k=1).fit(X, y).predict(X)
    return ("k-NN fits trivially separable data", pred == y, f"pred={pred}")


def _check_reproducibility():
    cfg = DatasetConfig(n_per_class=2, seed=7)
    first = generate_dataset(cfg)
    second = generate_dataset(cfg)
    same = all(np.array_equal(a.waveform, b.waveform) for a, b in zip(first, second))
    return ("same seed regenerates identical waveforms", same,
            f"{len(first)} utterances compared sample-for-sample")


def _check_split():
    cfg = DatasetConfig(n_per_class=10, seed=3)
    utterances = generate_dataset(cfg)
    train, test = stratified_split(utterances, 0.3, seed=3)
    ids = [u.uid for u in train] + [u.uid for u in test]
    ok = len(ids) == len(set(ids)) == len(utterances) and len(test) == 12
    return ("stratified split is disjoint, complete, 30% test", ok,
            f"train={len(train)}, test={len(test)}")


def run_checks():
    """Run all validation checks.

    Returns:
        List of ``(name, passed, detail)`` triples.
    """
    checks = [
        _check_mel_anchor(),
        _check_mel_roundtrip(),
        _check_filterbank(),
        _check_hamming(),
        _check_pre_emphasis(),
        _check_framing(),
        _check_dct_constant(),
        _check_dct_orthonormal(),
        _check_delta_constant(),
        _check_mfcc_tone_stability(),
        _check_f0_recovery(120.0),
        _check_f0_recovery(200.0),
        _check_rms_sine(),
        _check_zcr_sine(),
        _check_centroid_tone(),
        _check_confusion_bookkeeping(),
        _check_knn_separable(),
        _check_reproducibility(),
        _check_split(),
    ]
    return [(name, bool(passed), detail) for name, passed, detail in checks]
