"""Core DSP primitives: pre-emphasis, framing, mel scale, DCT-II.

Everything here is implemented from first principles on top of numpy FFTs so
each step can be checked by hand (see ``docs/FORMULAS.md`` and the
validation suite in :mod:`speech_signal_lab.validate`).

The mel scale uses the HTK formula (Young et al., *The HTK Book*):

    mel(f) = 2595 * log10(1 + f / 700)

which maps 1000 Hz to approximately 1000 mel.
"""

import numpy as np


def pre_emphasis(signal, coeff=0.97):
    """Apply first-order pre-emphasis ``y[n] = x[n] - coeff * x[n-1]``.

    The first sample is passed through unchanged (``y[0] = x[0]``), the
    usual convention in speech front-ends.

    Args:
        signal: 1-D waveform.
        coeff: Pre-emphasis coefficient, typically 0.97.

    Returns:
        Emphasized waveform as a float64 array of the same length.
    """
    x = np.asarray(signal, dtype=np.float64)
    if x.size == 0:
        return x.copy()
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - coeff * x[:-1]
    return y


def frame_signal(signal, frame_len, hop_len):
    """Slice a waveform into overlapping frames, zero-padding the tail.

    Args:
        signal: 1-D waveform.
        frame_len: Frame length in samples (> 0).
        hop_len: Hop between frame starts in samples (> 0).

    Returns:
        Array of shape ``(n_frames, frame_len)``. The number of frames is
        ``1 + ceil(max(0, len - frame_len) / hop_len)``; the signal is
        zero-padded so the final frame is complete.
    """
    if frame_len <= 0 or hop_len <= 0:
        raise ValueError("frame_len and hop_len must be positive")
    x = np.asarray(signal, dtype=np.float64)
    if x.size == 0:
        return np.zeros((0, frame_len), dtype=np.float64)
    if x.size <= frame_len:
        n_frames = 1
    else:
        n_frames = 1 + int(np.ceil((x.size - frame_len) / hop_len))
    padded_len = (n_frames - 1) * hop_len + frame_len
    padded = np.zeros(padded_len, dtype=np.float64)
    padded[: x.size] = x
    starts = np.arange(n_frames) * hop_len
    idx = starts[:, None] + np.arange(frame_len)[None, :]
    return padded[idx]


def hamming_window(n):
    """Return the length-``n`` Hamming window ``0.54 - 0.46*cos(2*pi*k/(n-1))``.

    Args:
        n: Window length in samples (>= 1).

    Returns:
        Window array; endpoints are 0.08 and the centre is ~1.0.
    """
    if n < 1:
        raise ValueError("window length must be >= 1")
    if n == 1:
        return np.ones(1, dtype=np.float64)
    k = np.arange(n, dtype=np.float64)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * k / (n - 1))


def power_spectrum(frames, n_fft):
    """Compute the one-sided power spectrum of each frame.

    Args:
        frames: Array of shape ``(n_frames, frame_len)`` (already windowed).
        n_fft: FFT size; frames are zero-padded or truncated to it.

    Returns:
        Array of shape ``(n_frames, n_fft // 2 + 1)`` with
        ``|rfft(frame)|**2 / n_fft`` per bin.
    """
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim == 1:
        frames = frames[None, :]
    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    return (np.abs(spectrum) ** 2) / float(n_fft)


def hz_to_mel(freq_hz):
    """Convert Hz to mel with the HTK formula ``2595 * log10(1 + f/700)``.

    Args:
        freq_hz: Frequency in Hz (scalar or array, >= 0).

    Returns:
        Mel value(s); ``hz_to_mel(1000)`` is approximately 1000.
    """
    f = np.asarray(freq_hz, dtype=np.float64)
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_to_hz(mel):
    """Convert mel to Hz, the inverse of :func:`hz_to_mel`.

    Args:
        mel: Mel value (scalar or array).

    Returns:
        Frequency in Hz: ``700 * (10 ** (mel / 2595) - 1)``.
    """
    m = np.asarray(mel, dtype=np.float64)
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(n_filters, n_fft, sample_rate, fmin_hz=0.0, fmax_hz=None):
    """Build a triangular mel filterbank.

    Filter edges are equally spaced on the mel scale between ``fmin_hz``
    and ``fmax_hz`` (default Nyquist). Each filter rises linearly from its
    left edge to its centre and falls to its right edge, in FFT-bin space.

    Args:
        n_filters: Number of triangular filters (> 0).
        n_fft: FFT size the bank will multiply.
        sample_rate: Sampling rate in Hz.
        fmin_hz: Lowest filter edge.
        fmax_hz: Highest filter edge; defaults to ``sample_rate / 2``.

    Returns:
        Array of shape ``(n_filters, n_fft // 2 + 1)``, non-negative, with
        each row peaking at (approximately) 1.0 at its centre bin.
    """
    if n_filters <= 0:
        raise ValueError("n_filters must be positive")
    if fmax_hz is None:
        fmax_hz = sample_rate / 2.0
    n_bins = n_fft // 2 + 1
    mel_points = np.linspace(hz_to_mel(fmin_hz), hz_to_mel(fmax_hz), n_filters + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bin_points = np.clip(bin_points, 0, n_bins - 1)

    bank = np.zeros((n_filters, n_bins), dtype=np.float64)
    for m in range(n_filters):
        left, centre, right = bin_points[m], bin_points[m + 1], bin_points[m + 2]
        if centre <= left:
            centre = left + 1
        if right <= centre:
            right = centre + 1
        for k in range(left, centre):
            bank[m, k] = (k - left) / (centre - left)
        for k in range(centre, right):
            bank[m, k] = (right - k) / (right - centre)
        bank[m, centre] = 1.0
    return bank


def dct_ii_matrix(n_coeffs, n_inputs):
    """Build the orthonormal DCT-II matrix of shape ``(n_coeffs, n_inputs)``.

    Row ``k`` is ``sqrt(2/N) * cos(pi * k * (2n + 1) / (2N))`` with the
    ``k = 0`` row scaled by an extra ``1/sqrt(2)`` so the full square
    matrix is orthonormal. Applied to a constant vector, only coefficient
    0 is non-zero.

    Args:
        n_coeffs: Number of output coefficients (rows), 1..n_inputs.
        n_inputs: Input length N.

    Returns:
        DCT-II matrix as a float64 array.
    """
    if not 1 <= n_coeffs <= n_inputs:
        raise ValueError("n_coeffs must be between 1 and n_inputs")
    k = np.arange(n_coeffs, dtype=np.float64)[:, None]
    n = np.arange(n_inputs, dtype=np.float64)[None, :]
    matrix = np.sqrt(2.0 / n_inputs) * np.cos(np.pi * k * (2.0 * n + 1.0) / (2.0 * n_inputs))
    matrix[0, :] *= 1.0 / np.sqrt(2.0)
    return matrix
