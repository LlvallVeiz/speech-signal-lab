"""speech-signal-lab: synthetic speech signals, MFCC from scratch, prosody,
and emotion-class classification (numpy only).

Educational lab on synthetic data with known ground truth — not a tool for
analysing real human emotion.
"""

from .config import ExperimentConfig
from .pipeline import run_experiment
from .validate import run_checks

__version__ = "1.0.0"
__all__ = ["ExperimentConfig", "run_experiment", "run_checks", "__version__"]
