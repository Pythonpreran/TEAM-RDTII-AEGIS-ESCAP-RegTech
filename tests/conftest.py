"""Shared pytest fixtures and path setup for the RDTII-AEGIS test suite.

Ensures ``src/`` is importable as ``aegis`` even without an editable install,
and centralizes Hypothesis settings profiles used across property tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the src/ layout importable (aegis.*) without requiring an editable install.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    from hypothesis import settings

    # All correctness properties run a minimum of 100 examples (design convention).
    settings.register_profile("aegis", max_examples=100)
    settings.load_profile("aegis")
except ImportError:  # pragma: no cover - hypothesis is a dev dependency
    pass
