"""Configuration dataclasses for audio, MFCC extraction, and experiments."""

from dataclasses import dataclass, field

from .constants import SAMPLE_RATE


@dataclass(frozen=True)
class AudioConfig:
    """Waveform-level settings shared by synthesis and analysis.

    Attributes:
        sample_rate: Samples per second (Hz).
        frame_ms: Analysis frame length in milliseconds.
        hop_ms: Hop between successive frames in milliseconds.
        pre_emphasis: First-order pre-emphasis coefficient (0 disables).
    """

    sample_rate: int = SAMPLE_RATE
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    pre_emphasis: float = 0.97

    @property
    def frame_len(self) -> int:
        """Frame length in samples."""
        return int(round(self.sample_rate * self.frame_ms / 1000.0))

    @property
    def hop_len(self) -> int:
        """Hop length in samples."""
        return int(round(self.sample_rate * self.hop_ms / 1000.0))


@dataclass(frozen=True)
class MFCCConfig:
    """Settings for the from-scratch MFCC pipeline.

    Attributes:
        n_fft: FFT size (zero-padded from the frame length).
        n_mels: Number of triangular mel filters.
        n_mfcc: Number of cepstral coefficients kept (including c0).
        fmin_hz: Lowest mel filter edge in Hz.
        fmax_hz: Highest mel filter edge in Hz (None = Nyquist).
        delta_window: Half-width of the delta regression window (frames).
        log_floor: Lower bound applied before the logarithm.
    """

    n_fft: int = 512
    n_mels: int = 26
    n_mfcc: int = 13
    fmin_hz: float = 0.0
    fmax_hz: float = None
    delta_window: int = 2
    log_floor: float = 1e-10


@dataclass(frozen=True)
class ProsodyConfig:
    """Settings for F0 / energy / spectral prosody extraction.

    Attributes:
        f0_min_hz: Lowest F0 considered by the autocorrelation search.
        f0_max_hz: Highest F0 considered by the autocorrelation search.
        voicing_threshold: Minimum normalized autocorrelation peak for a
            frame to count as voiced.
    """

    f0_min_hz: float = 50.0
    f0_max_hz: float = 400.0
    voicing_threshold: float = 0.30


@dataclass(frozen=True)
class DatasetConfig:
    """Settings for synthetic dataset generation and splitting.

    Attributes:
        n_per_class: Utterances generated per emotion class.
        seed: Master seed; every utterance derives its own seed from it.
        test_fraction: Fraction of each class held out for testing.
        noise_snr_db: Signal-to-noise ratio of the added white noise.
    """

    n_per_class: int = 30
    seed: int = 42
    test_fraction: float = 0.30
    noise_snr_db: float = 30.0


@dataclass(frozen=True)
class ExperimentConfig:
    """Full end-to-end experiment configuration.

    Attributes:
        audio: Audio/frame settings.
        mfcc: MFCC settings.
        prosody: Prosody settings.
        dataset: Dataset settings.
        knn_k: Neighbourhood size for the k-NN classifier.
    """

    audio: AudioConfig = field(default_factory=AudioConfig)
    mfcc: MFCCConfig = field(default_factory=MFCCConfig)
    prosody: ProsodyConfig = field(default_factory=ProsodyConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    knn_k: int = 3
