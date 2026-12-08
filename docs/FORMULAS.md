# Formulas

Every formula below is implemented in `src/speech_signal_lab/` and most are
pinned by a hand-checkable test in `validate.py` / `tests/`. Sampling rate
`fs = 16000 Hz` throughout.

## Synthesis

**Glottal source.** With per-sample F0 `f0[n]`, phase is the cumulative
integral `phi[n] = 2*pi * sum_{m<=n} f0[m] / fs`, and the source is a
harmonic sum with spectral tilt `a`:

```
s[n] = sum_{k=1..K} k^(-a) * sin(k * phi[n])
```

`K` is capped so harmonics stay below Nyquist for the highest F0 in the
contour. The source is peak-normalized to 1.

**Formant resonator.** Each formant is a two-pole resonator
`H(z) = 1 / (1 - 2R cos(theta) z^-1 + R^2 z^-2)` with
`R = exp(-pi * BW / fs)` and `theta = 2*pi*F / fs`. It is applied by
convolution with the analytic impulse response

```
h[n] = R^n * sin((n+1) * theta) / sin(theta)
```

truncated once `R^n < 1e-4`. Three resonators (F1, F2, F3) cascade per
vowel segment.

**F0 contour.** `f0(t) = base * (1 + trend * (t/T - 1/2)) * (1 + wobble *
sin(4*pi*t))`, where `base` includes a per-utterance jitter of up to
±8%.

**Noise.** White Gaussian noise is added at a fixed SNR:
`P_noise = P_signal / 10^(SNR_dB/10)` with SNR = 30 dB by default.

## MFCC front-end

**Pre-emphasis:** `y[0] = x[0]`, `y[n] = x[n] - 0.97 * x[n-1]`.

**Framing:** frame length 400 samples (25 ms), hop 160 (10 ms). Frame
count `1 + ceil(max(0, N - 400) / 160)`; the tail is zero-padded.

**Hamming window:** `w[k] = 0.54 - 0.46 * cos(2*pi*k / (N-1))`
(endpoints 0.08, centre 1.0).

**Power spectrum:** `P = |rfft(frame, 512)|^2 / 512` (257 bins).

**Mel scale (HTK):** `mel(f) = 2595 * log10(1 + f/700)`;
inverse `f = 700 * (10^(mel/2595) - 1)`. Anchor: `mel(1000) = 999.99`.

**Mel filterbank:** 26 triangular filters whose edges are equally spaced
in mel between 0 Hz and Nyquist; each filter peaks at 1.0 at its centre
bin. Mel energy `E_m = sum_k P[k] * H_m[k]`.

**Log + DCT-II:** `L_m = ln(max(E_m, 1e-10))`, then the orthonormal
DCT-II `c_j = sqrt(2/26) * s_j * sum_m L_m cos(pi * j * (2m+1) / 52)`
with `s_0 = 1/sqrt(2)`, `s_j = 1` otherwise. The first 13 coefficients
(including c0) are kept.

**Deltas:** `delta[t] = sum_{n=1..2} n * (x[t+n] - x[t-n]) / (2 * (1+4))`
with edge replication; the delta of a constant sequence is 0.

## Prosody

**RMS:** `sqrt(mean(x^2))` per frame; a sine of amplitude A gives
`A / sqrt(2)`.

**Zero-crossing rate:** fraction of adjacent sample pairs whose sign
changes; a sine at frequency f gives about `2f/fs`.

**Spectral centroid:** `sum_k f_k P[k] / sum_k P[k]` with `f_k = k*fs/512`.

**Autocorrelation F0:** per frame, mean-removed autocorrelation via FFT,
normalized by its zero-lag value; the peak lag in `[fs/400, fs/50]` is
refined by parabolic interpolation `shift = 0.5*(a-c)/(a-2b+c)` and
`F0 = fs / (lag + shift)`. Frames with peak strength < 0.30 are unvoiced.

**F0 slope:** least-squares line through voiced (time, F0) points.

## Features and classification

Per utterance: MFCC mean (13) + MFCC std (13) + mean |delta| (13) +
prosody (F0 mean/std/min/max/range/slope, voiced fraction, RMS mean/std,
ZCR mean, centroid mean/std, duration) = **52 features**.

**Standardization:** `z = (x - mean_train) / max(std_train, 1e-12)`.

**k-NN:** Euclidean distance on standardized features, majority vote of
k = 3 neighbours; ties break toward the closest neighbour's label, then
canonical label order (deterministic).

**Nearest centroid:** per-class mean of standardized training features;
predict the closest centroid.

**Metrics:** accuracy = correct / total; per-class accuracy = recall
(correct / support); precision = correct / predicted-as-class. Confusion
matrix rows are true labels, columns predicted labels, so row sums equal
class supports.
