"""Constants for the synthetic speech lab: labels, vowels, emotion profiles.

The numbers here are *teaching parameters*, not measurements of human
speakers. Vowel formant targets are representative adult values in the
tradition of Peterson & Barney (1952); emotion profiles are deliberately
separated synthetic settings (base F0, contour trend, duration, energy,
spectral tilt) so that the feature/classification pipeline can be studied
against known ground truth. They must not be read as claims about how real
people sound when happy, sad, or angry. See ``docs/RESEARCH.md``.
"""

from dataclasses import dataclass

SAMPLE_RATE = 16000

#: Class labels, in canonical order used everywhere (confusion matrices etc.).
LABELS = ("neutral", "happy", "sad", "angry")


@dataclass(frozen=True)
class Vowel:
    """Formant targets for one synthetic vowel.

    Attributes:
        name: IPA-ish label used in metadata (``a``, ``e``, ``i``, ``o``, ``u``).
        formants_hz: (F1, F2, F3) resonance frequencies in Hz.
        bandwidths_hz: (B1, B2, B3) resonator bandwidths in Hz.
    """

    name: str
    formants_hz: tuple
    bandwidths_hz: tuple


#: Representative vowel formant targets (adult, Hz). Values follow the
#: classic Peterson & Barney (1952) style averages rounded for teaching use;
#: bandwidths are typical narrow values so resonances stay audible in the
#: mel spectrogram.
VOWELS = {
    "a": Vowel("a", (730.0, 1090.0, 2440.0), (80.0, 90.0, 120.0)),
    "e": Vowel("e", (530.0, 1840.0, 2480.0), (70.0, 100.0, 120.0)),
    "i": Vowel("i", (270.0, 2290.0, 3010.0), (60.0, 110.0, 140.0)),
    "o": Vowel("o", (570.0, 840.0, 2410.0), (80.0, 90.0, 120.0)),
    "u": Vowel("u", (300.0, 870.0, 2240.0), (60.0, 90.0, 120.0)),
}

VOWEL_NAMES = tuple(VOWELS.keys())


@dataclass(frozen=True)
class EmotionProfile:
    """Synthetic prosody settings for one emotion class.

    Attributes:
        label: Class label.
        f0_base_hz: Mean fundamental frequency before per-utterance jitter.
        f0_trend: Fractional F0 change from start to end of the utterance
            (e.g. ``0.20`` = rises 20%, ``-0.15`` = falls 15%).
        f0_wobble: Fractional sinusoidal F0 modulation depth.
        duration_s: Mean utterance duration in seconds.
        energy: Peak amplitude scale in (0, 1].
        spectral_tilt: Exponent of the harmonic amplitude falloff
            (amplitude of harmonic k is ``k ** -spectral_tilt``); smaller
            values sound harsher/brighter.
        n_vowels: (min, max) number of vowel segments per utterance.
    """

    label: str
    f0_base_hz: float
    f0_trend: float
    f0_wobble: float
    duration_s: float
    energy: float
    spectral_tilt: float
    n_vowels: tuple


#: Deliberately separated synthetic profiles. Real emotional speech varies
#: far more and overlaps heavily between classes; the separation here exists
#: so students can verify that the pipeline recovers known ground truth.
EMOTION_PROFILES = {
    "neutral": EmotionProfile(
        label="neutral", f0_base_hz=120.0, f0_trend=-0.05, f0_wobble=0.02,
        duration_s=0.80, energy=0.50, spectral_tilt=1.0, n_vowels=(4, 5),
    ),
    "happy": EmotionProfile(
        label="happy", f0_base_hz=175.0, f0_trend=0.20, f0_wobble=0.05,
        duration_s=0.65, energy=0.70, spectral_tilt=0.9, n_vowels=(4, 6),
    ),
    "sad": EmotionProfile(
        label="sad", f0_base_hz=95.0, f0_trend=-0.18, f0_wobble=0.01,
        duration_s=1.10, energy=0.35, spectral_tilt=1.2, n_vowels=(3, 4),
    ),
    "angry": EmotionProfile(
        label="angry", f0_base_hz=150.0, f0_trend=-0.08, f0_wobble=0.04,
        duration_s=0.70, energy=0.90, spectral_tilt=0.6, n_vowels=(5, 6),
    ),
}
