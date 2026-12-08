"""Formant synthesis of synthetic voiced utterances.

Source-filter model in the tradition of Fant (1960) and Klatt (1980): a
harmonic glottal-like source with a controllable spectral tilt is passed
through a cascade of three second-order resonators tuned to the F1/F2/F3
targets of each vowel segment. Resonators are applied by convolution with
their analytic impulse response

    h[n] = R**n * sin((n + 1) * theta) / sin(theta),
    R = exp(-pi * BW / fs),  theta = 2 * pi * F / fs,

which is the impulse response of ``H(z) = 1 / (1 - 2R cos(theta) z^-1 +
R^2 z^-2)``. The response is truncated once ``R**n`` falls below 1e-4.

Everything is seeded and reproducible: the same seed always produces the
identical waveform, and the true synthesis parameters (F0 track statistics,
vowel sequence, duration) are returned alongside the audio as ground truth.
"""

import numpy as np

from .constants import EMOTION_PROFILES, VOWELS, VOWEL_NAMES


def f0_track(profile, n_samples, sample_rate, rng):
    """Build a per-sample F0 contour for an emotion profile.

    The contour combines a linear trend (``f0_trend`` fractional change
    across the utterance), a slow sinusoidal wobble, and a per-utterance
    base-frequency jitter of up to +/-8% drawn from ``rng``.

    Args:
        profile: :class:`~speech_signal_lab.constants.EmotionProfile`.
        n_samples: Number of samples in the utterance.
        sample_rate: Sampling rate in Hz.
        rng: ``numpy.random.Generator`` for the jitter draw.

    Returns:
        ``(track, base_hz)`` where ``track`` is the per-sample F0 in Hz and
        ``base_hz`` is the jittered base frequency actually used.
    """
    jitter = 1.0 + rng.uniform(-0.08, 0.08)
    base_hz = profile.f0_base_hz * jitter
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    duration = n_samples / sample_rate
    progress = t / duration if duration > 0 else np.zeros_like(t)
    trend = 1.0 + profile.f0_trend * (progress - 0.5)
    wobble = 1.0 + profile.f0_wobble * np.sin(2.0 * np.pi * 2.0 * t)
    return base_hz * trend * wobble, float(base_hz)


def glottal_source(f0_per_sample, sample_rate, spectral_tilt=1.0, max_harmonics=40):
    """Generate a harmonic source signal following an F0 contour.

    Phase is the cumulative integral of F0, so the waveform stays
    phase-continuous when F0 moves. Harmonic ``k`` has amplitude
    ``k ** -spectral_tilt``; harmonics above Nyquist for the highest F0 in
    the contour are dropped.

    Args:
        f0_per_sample: Per-sample F0 in Hz.
        sample_rate: Sampling rate in Hz.
        spectral_tilt: Harmonic amplitude falloff exponent.
        max_harmonics: Upper bound on the harmonic count.

    Returns:
        Source waveform (not yet formant-filtered), peak roughly 1.
    """
    f0 = np.asarray(f0_per_sample, dtype=np.float64)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    f0_max = float(np.max(f0)) if f0.size else 0.0
    if f0_max <= 0:
        return np.zeros_like(f0)
    n_harm = int(min(max_harmonics, (sample_rate / 2.0) // f0_max))
    n_harm = max(n_harm, 1)
    source = np.zeros_like(f0)
    for k in range(1, n_harm + 1):
        source += (k ** -spectral_tilt) * np.sin(k * phase)
    peak = np.max(np.abs(source))
    if peak > 0:
        source = source / peak
    return source


def resonator_impulse_response(freq_hz, bandwidth_hz, sample_rate, floor=1e-4):
    """Analytic impulse response of a two-pole resonator.

    Args:
        freq_hz: Resonance frequency in Hz.
        bandwidth_hz: Resonator bandwidth in Hz (controls decay).
        sample_rate: Sampling rate in Hz.
        floor: Truncate once ``R**n`` drops below this value.

    Returns:
        Impulse-response array ``h[n] = R**n * sin((n+1)theta) / sin(theta)``.
    """
    radius = np.exp(-np.pi * bandwidth_hz / sample_rate)
    theta = 2.0 * np.pi * freq_hz / sample_rate
    if radius >= 1.0:
        length = sample_rate
    else:
        length = int(np.ceil(np.log(floor) / np.log(radius))) + 1
    n = np.arange(length, dtype=np.float64)
    return (radius ** n) * np.sin((n + 1.0) * theta) / np.sin(theta)


def apply_formants(source_segment, vowel, sample_rate):
    """Filter a source segment through a vowel's F1/F2/F3 resonator cascade.

    Args:
        source_segment: Harmonic source samples for one vowel segment.
        vowel: :class:`~speech_signal_lab.constants.Vowel`.
        sample_rate: Sampling rate in Hz.

    Returns:
        Filtered segment, truncated back to the input length.
    """
    out = np.asarray(source_segment, dtype=np.float64)
    for freq, bw in zip(vowel.formants_hz, vowel.bandwidths_hz):
        h = resonator_impulse_response(freq, bw, sample_rate)
        out = np.convolve(out, h)[: out.size]
    return out


def _segment_envelope(n_samples, fade_samples):
    """Raised-cosine attack/release envelope for one vowel segment."""
    env = np.ones(n_samples, dtype=np.float64)
    fade = int(min(fade_samples, n_samples // 2))
    if fade > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
        env[:fade] = ramp
        env[-fade:] = ramp[::-1]
    return env


def synthesize_utterance(label, rng, sample_rate=16000, noise_snr_db=30.0):
    """Synthesize one labelled utterance with known ground-truth parameters.

    Args:
        label: One of ``neutral``, ``happy``, ``sad``, ``angry``.
        rng: ``numpy.random.Generator`` controlling all random draws.
        sample_rate: Sampling rate in Hz.
        noise_snr_db: SNR of added white noise; ``None`` disables noise.

    Returns:
        ``(waveform, params)`` where ``params`` records the true base F0,
        mean/min/max of the F0 track, duration, vowel sequence, and energy
        scale used. The waveform peak equals the profile energy (<= 1).
    """
    if label not in EMOTION_PROFILES:
        raise ValueError(f"unknown label: {label!r}")
    profile = EMOTION_PROFILES[label]
    duration_s = profile.duration_s * float(rng.uniform(0.9, 1.1))
    n_samples = int(round(duration_s * sample_rate))
    track, base_hz = f0_track(profile, n_samples, sample_rate, rng)
    source = glottal_source(track, sample_rate, profile.spectral_tilt)

    n_vowels = int(rng.integers(profile.n_vowels[0], profile.n_vowels[1] + 1))
    vowel_seq = [VOWEL_NAMES[i] for i in rng.integers(0, len(VOWEL_NAMES), size=n_vowels)]
    bounds = np.linspace(0, n_samples, n_vowels + 1).astype(int)

    waveform = np.zeros(n_samples, dtype=np.float64)
    fade = int(0.01 * sample_rate)
    for i, vowel_name in enumerate(vowel_seq):
        start, end = bounds[i], bounds[i + 1]
        segment = apply_formants(source[start:end], VOWELS[vowel_name], sample_rate)
        waveform[start:end] = segment * _segment_envelope(end - start, fade)

    peak = np.max(np.abs(waveform))
    if peak > 0:
        waveform = waveform / peak * profile.energy

    if noise_snr_db is not None:
        signal_power = float(np.mean(waveform ** 2))
        if signal_power > 0:
            noise_power = signal_power / (10.0 ** (noise_snr_db / 10.0))
            waveform = waveform + rng.normal(0.0, np.sqrt(noise_power), size=n_samples)

    params = {
        "label": label,
        "f0_base_hz": base_hz,
        "f0_mean_hz": float(np.mean(track)),
        "f0_min_hz": float(np.min(track)),
        "f0_max_hz": float(np.max(track)),
        "duration_s": n_samples / sample_rate,
        "energy": profile.energy,
        "vowels": vowel_seq,
        "sample_rate": sample_rate,
    }
    return waveform, params


def synthesize_vowel(f0_hz, vowel_name="a", duration_s=0.5, sample_rate=16000):
    """Synthesize a steady vowel at a constant F0 (for F0-recovery checks).

    Args:
        f0_hz: Constant fundamental frequency in Hz.
        vowel_name: Key into :data:`speech_signal_lab.constants.VOWELS`.
        duration_s: Duration in seconds.
        sample_rate: Sampling rate in Hz.

    Returns:
        Waveform with peak amplitude 0.8 and no added noise.
    """
    if vowel_name not in VOWELS:
        raise ValueError(f"unknown vowel: {vowel_name!r}")
    n_samples = int(round(duration_s * sample_rate))
    track = np.full(n_samples, float(f0_hz))
    source = glottal_source(track, sample_rate, spectral_tilt=1.0)
    waveform = apply_formants(source, VOWELS[vowel_name], sample_rate)
    waveform = waveform * _segment_envelope(n_samples, int(0.01 * sample_rate))
    peak = np.max(np.abs(waveform))
    if peak > 0:
        waveform = waveform / peak * 0.8
    return waveform


def synthesize_tone(freq_hz, duration_s=0.5, sample_rate=16000, amplitude=0.8):
    """Synthesize a pure sine tone (for hand-checkable DSP validation).

    Args:
        freq_hz: Tone frequency in Hz.
        duration_s: Duration in seconds.
        sample_rate: Sampling rate in Hz.
        amplitude: Peak amplitude.

    Returns:
        Sine waveform ``amplitude * sin(2*pi*freq*t)``.
    """
    t = np.arange(int(round(duration_s * sample_rate)), dtype=np.float64) / sample_rate
    return amplitude * np.sin(2.0 * np.pi * freq_hz * t)
