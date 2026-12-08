# Changelog

## 1.0.0
- Initial release: formant synthesis of synthetic voiced utterances
  (harmonic glottal source + F1/F2/F3 resonator cascade) for four
  synthetic emotion classes with known ground truth; MFCC pipeline from
  scratch (pre-emphasis, framing, Hamming, FFT, HTK mel filterbank,
  log, DCT-II, deltas); prosody features (autocorrelation F0, RMS, ZCR,
  spectral centroid); k-NN and nearest-centroid classifiers with
  stratified held-out evaluation; 19 hand-checkable validation checks;
  Markdown/HTML reports and hand-written SVG charts. numpy only.
