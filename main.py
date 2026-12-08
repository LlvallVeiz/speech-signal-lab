#!/usr/bin/env python3
"""CLI entry point without installation: ``python main.py demo``."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from speech_signal_lab.cli import main

if __name__ == "__main__":
    sys.exit(main())
