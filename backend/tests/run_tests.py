"""Runs the whole backend suite. Same as ``python -m pytest`` from the backend folder."""
import sys
from pathlib import Path

import pytest

if __name__ == "__main__":
    raise SystemExit(pytest.main([str(Path(__file__).parent), *sys.argv[1:]]))
