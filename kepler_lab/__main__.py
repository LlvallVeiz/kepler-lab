"""Entry point for ``python -m kepler_lab``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
