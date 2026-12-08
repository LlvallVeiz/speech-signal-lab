"""MFCC pipeline implemented from scratch (no librosa).

Chain: pre-emphasis -> framing -> Hamming window -> FFT power spectrum ->
triangular mel filterbank -> log -> DCT-II -> MFCC, plus regression deltas.
This follows the classic front-end of Davis & Mermelstein (1980) as
popularized by HTK-style recipes; see ``docs/RESEARCH.md``.
"""

import numpy as np

from .config import AudioConfig, MFCCConfig
from .dsp import dct_ii_matrix, frame_signal, hamming_window, mel_filterbank, power_spectrum, pre_emphasis


def log_mel_spectrogram(waveform, audio_cfg=None, mfcc_cfg=None):
    """Compute the log mel spectrogram of a waveform.

    Args:
        waveform: 1-D audio samples.
        audio_cfg: Frame/hop/pre-emphasis settings.
        mfcc_cfg: FFT/filterbank settings.

    Returns:
        Array of shape ``(n_frames, n_mels)`` with natural-log mel energies
        (floored at ``mfcc_cfg.log_floor`` before the log).
    """
    audio_cfg = audio_cfg or AudioConfig()
    mfcc_cfg = mfcc_cfg or MFCCConfig()
    emphasized = pre_emphasis(waveform, audio_cfg.pre_emphasis)
    frames = frame_signal(emphasized, audio_cfg.frame_len, audio_cfg.hop_len)
    if frames.shape[0] == 0:
        return np.zeros((0, mfcc_cfg.n_mels), dtype=np.float64)
    windowed = frames * hamming_window(audio_cfg.frame_len)
    power = power_spectrum(windowed, mfcc_cfg.n_fft)
    bank = mel_filterbank(
        mfcc_cfg.n_mels, mfcc_cfg.n_fft, audio_cfg.sample_rate,
        mfcc_cfg.fmin_hz, mfcc_cfg.fmax_hz,
    )
    mel_energy = power @ bank.T
    return np.log(np.maximum(mel_energy, mfcc_cfg.log_floor))


def compute_mfcc(waveform, audio_cfg=None, mfcc_cfg=None):
    """Compute MFCCs (including c0) for a waveform.

    Args:
        waveform: 1-D audio samples.
        audio_cfg: Frame/hop/pre-emphasis settings.
        mfcc_cfg: FFT/filterbank/DCT settings.

    Returns:
        Array of shape ``(n_frames, n_mfcc)``.
    """
    mfcc_cfg = mfcc_cfg or MFCCConfig()
    log_mel = log_mel_spectrogram(waveform, audio_cfg, mfcc_cfg)
    if log_mel.shape[0] == 0:
        return np.zeros((0, mfcc_cfg.n_mfcc), dtype=np.float64)
    dct = dct_ii_matrix(mfcc_cfg.n_mfcc, mfcc_cfg.n_mels)
    return log_mel @ dct.T


def compute_delta(features, window=2):
    """Compute regression deltas of a frame-level feature matrix.

    ``delta[t] = sum_{n=1..window} n * (x[t+n] - x[t-n]) / (2 * sum n^2)``
    with edge frames replicated. The delta of a constant sequence is zero.

    Args:
        features: Array of shape ``(n_frames, n_dims)``.
        window: Half-width of the regression window in frames (>= 1).

    Returns:
        Delta array of the same shape.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    x = np.asarray(features, dtype=np.float64)
    if x.shape[0] == 0:
        return x.copy()
    padded = np.pad(x, ((window, window), (0, 0)), mode="edge")
    denominator = 2.0 * sum(n * n for n in range(1, window + 1))
    delta = np.zeros_like(x)
    for n in range(1, window + 1):
        delta += n * (padded[window + n: window + n + x.shape[0]] - padded[window - n: window - n + x.shape[0]])
    return delta / denominator


def mfcc_with_delta(waveform, audio_cfg=None, mfcc_cfg=None):
    """Compute MFCCs concatenated with their deltas.

    Args:
        waveform: 1-D audio samples.
        audio_cfg: Frame/hop/pre-emphasis settings.
        mfcc_cfg: MFCC settings (``delta_window`` controls the deltas).

    Returns:
        Array of shape ``(n_frames, 2 * n_mfcc)``: MFCC block then delta block.
    """
    mfcc_cfg = mfcc_cfg or MFCCConfig()
    mfcc = compute_mfcc(waveform, audio_cfg, mfcc_cfg)
    delta = compute_delta(mfcc, mfcc_cfg.delta_window)
    return np.hstack([mfcc, delta])
