"""Prosodic and spectral frame features: F0, RMS energy, ZCR, centroid.

F0 is estimated by normalized autocorrelation with parabolic peak
interpolation, the classical time-domain approach reviewed by Rabiner &
Schafer; YIN (de Cheveigne & Kawahara, 2002) is the better-known refinement
and is cited for context in ``docs/RESEARCH.md`` but not implemented here.
"""

import numpy as np

from .config import AudioConfig, ProsodyConfig
from .dsp import frame_signal, hamming_window, power_spectrum


def frame_rms(frames):
    """Root-mean-square energy of each frame.

    Args:
        frames: Array of shape ``(n_frames, frame_len)``.

    Returns:
        1-D array of RMS values; a sine of amplitude A gives A/sqrt(2).
    """
    frames = np.asarray(frames, dtype=np.float64)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def frame_zcr(frames):
    """Zero-crossing rate of each frame (crossings per sample).

    Args:
        frames: Array of shape ``(n_frames, frame_len)``.

    Returns:
        1-D array in [0, 1]; a sine at frequency f gives about ``2f/fs``.
    """
    frames = np.asarray(frames, dtype=np.float64)
    signs = np.sign(frames)
    crossings = np.abs(np.diff(signs, axis=1)) > 0
    return np.mean(crossings, axis=1)


def spectral_centroid(power, sample_rate, n_fft):
    """Spectral centroid (Hz) of each power-spectrum frame.

    Args:
        power: Array of shape ``(n_frames, n_fft // 2 + 1)``.
        sample_rate: Sampling rate in Hz.
        n_fft: FFT size used for ``power``.

    Returns:
        1-D array of centroids; a pure tone's centroid sits at the tone.
    """
    power = np.asarray(power, dtype=np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    totals = np.sum(power, axis=1)
    totals = np.where(totals <= 0, 1.0, totals)
    return (power @ freqs) / totals


def autocorrelation_f0(frame, sample_rate, f0_min_hz=50.0, f0_max_hz=400.0):
    """Estimate F0 of one frame by normalized autocorrelation.

    The frame is mean-removed; autocorrelation is computed via FFT and
    normalized by its zero-lag value. The best lag in
    ``[fs/f0_max, fs/f0_min]`` is refined by parabolic interpolation.

    Args:
        frame: 1-D frame samples.
        sample_rate: Sampling rate in Hz.
        f0_min_hz: Lowest F0 to consider.
        f0_max_hz: Highest F0 to consider.

    Returns:
        ``(f0_hz, strength)`` where ``strength`` is the normalized
        autocorrelation at the chosen lag in [0, 1]; ``f0_hz`` is 0.0 for
        silent/degenerate frames.
    """
    x = np.asarray(frame, dtype=np.float64)
    x = x - np.mean(x)
    if x.size < 4 or np.all(x == 0):
        return 0.0, 0.0
    n_fft = 1 << int(np.ceil(np.log2(2 * x.size)))
    spectrum = np.fft.rfft(x, n=n_fft)
    autocorr = np.fft.irfft(spectrum * np.conj(spectrum), n=n_fft)[: x.size]
    if autocorr[0] <= 0:
        return 0.0, 0.0
    autocorr = autocorr / autocorr[0]
    min_lag = max(1, int(np.floor(sample_rate / f0_max_hz)))
    max_lag = min(x.size - 2, int(np.ceil(sample_rate / f0_min_hz)))
    if max_lag <= min_lag:
        return 0.0, 0.0
    lag = min_lag + int(np.argmax(autocorr[min_lag: max_lag + 1]))
    strength = float(autocorr[lag])
    # Parabolic interpolation around the peak for sub-sample lag precision.
    if 0 < lag < x.size - 1:
        a, b, c = autocorr[lag - 1], autocorr[lag], autocorr[lag + 1]
        denom = a - 2.0 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
        shift = float(np.clip(shift, -1.0, 1.0))
    else:
        shift = 0.0
    f0 = sample_rate / (lag + shift)
    return float(f0), strength


def f0_track(waveform, audio_cfg=None, prosody_cfg=None):
    """Estimate an F0 track over a waveform.

    Args:
        waveform: 1-D audio samples.
        audio_cfg: Frame/hop settings.
        prosody_cfg: F0 search range and voicing threshold.

    Returns:
        ``(times_s, f0_hz, voiced)``: frame-centre times, F0 estimates
        (0.0 where unvoiced), and the boolean voicing mask. A frame is
        voiced when its autocorrelation strength reaches the threshold.
    """
    audio_cfg = audio_cfg or AudioConfig()
    prosody_cfg = prosody_cfg or ProsodyConfig()
    frames = frame_signal(waveform, audio_cfg.frame_len, audio_cfg.hop_len)
    n_frames = frames.shape[0]
    times = (np.arange(n_frames) * audio_cfg.hop_len + audio_cfg.frame_len / 2.0) / audio_cfg.sample_rate
    f0 = np.zeros(n_frames, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        estimate, strength = autocorrelation_f0(
            frames[i], audio_cfg.sample_rate, prosody_cfg.f0_min_hz, prosody_cfg.f0_max_hz
        )
        if strength >= prosody_cfg.voicing_threshold and estimate > 0:
            f0[i] = estimate
            voiced[i] = True
    return times, f0, voiced


def summarize_f0(times, f0, voiced):
    """Summarize an F0 track over its voiced frames.

    Args:
        times: Frame-centre times in seconds.
        f0: F0 estimates (0 where unvoiced).
        voiced: Boolean voicing mask.

    Returns:
        Dict with ``mean``, ``std``, ``min``, ``max``, ``range`` (Hz),
        ``slope`` (Hz/second from a least-squares line), and
        ``voiced_fraction``. All-zero statistics when nothing is voiced.
    """
    times = np.asarray(times, dtype=np.float64)
    f0 = np.asarray(f0, dtype=np.float64)
    voiced = np.asarray(voiced, dtype=bool)
    fraction = float(np.mean(voiced)) if voiced.size else 0.0
    if not np.any(voiced):
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0,
                "range": 0.0, "slope": 0.0, "voiced_fraction": fraction}
    v = f0[voiced]
    t = times[voiced]
    if t.size >= 2 and np.ptp(t) > 0:
        slope = float(np.polyfit(t, v, 1)[0])
    else:
        slope = 0.0
    return {
        "mean": float(np.mean(v)),
        "std": float(np.std(v)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "range": float(np.max(v) - np.min(v)),
        "slope": slope,
        "voiced_fraction": fraction,
    }


def frame_prosody(waveform, audio_cfg=None, prosody_cfg=None, n_fft=512):
    """Compute per-frame prosody arrays for a waveform.

    Args:
        waveform: 1-D audio samples.
        audio_cfg: Frame/hop settings.
        prosody_cfg: F0 settings.
        n_fft: FFT size for the spectral centroid.

    Returns:
        Dict with ``times``, ``f0``, ``voiced``, ``rms``, ``zcr``, and
        ``centroid`` arrays, one entry per frame.
    """
    audio_cfg = audio_cfg or AudioConfig()
    frames = frame_signal(waveform, audio_cfg.frame_len, audio_cfg.hop_len)
    times, f0, voiced = f0_track(waveform, audio_cfg, prosody_cfg)
    windowed = frames * hamming_window(audio_cfg.frame_len)
    power = power_spectrum(windowed, n_fft)
    return {
        "times": times,
        "f0": f0,
        "voiced": voiced,
        "rms": frame_rms(frames),
        "zcr": frame_zcr(frames),
        "centroid": spectral_centroid(power, audio_cfg.sample_rate, n_fft),
    }
