"""Module entry point: ``python -m speech_signal_lab ...``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
