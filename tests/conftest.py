"""Where the `cad` extra is not installed, the tests that need it are skipped instead of failing at import.

The robot's computer installs with `uv sync --frozen --extra vision`: no CadQuery, so 22 test modules could not even be
collected there and `pytest` ran nothing, on the one machine where the Linux-only parts of the driver (SocketCAN, the
actuator lock, real-time scheduling) can be tested at all (Fable R4 R4-SW-9). The CAD modules import CadQuery at the
top, so the hook below skips whichever test module, or test, first reaches for a package of that extra.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = str(Path(__file__).resolve().parent.parent)
CAD_EXTRA = ("cadquery", "ezdxf", "matplotlib", "pymupdf")
"""Import names of pyproject.toml's `cad` extra."""
MISSING = frozenset(name for name in CAD_EXTRA if importlib.util.find_spec(name) is None)


class _SkipWithoutCad:
    """An import hook: this repository's code importing a missing `cad` package skips the test (or test module) that
    led there. Imports from installed libraries are left alone: some try an optional package and catch ImportError."""

    def find_spec(self, name: str, path=None, target=None):
        if name.partition(".")[0] in MISSING:
            frame = sys._getframe(1)
            while frame is not None and "importlib" in frame.f_code.co_filename:
                frame = frame.f_back
            if frame is not None and frame.f_code.co_filename.startswith(ROOT) and "/.venv/" not in frame.f_code.co_filename:
                pytest.skip(f"needs {name}: uv sync --extra cad", allow_module_level=True)
        return None


if MISSING:
    sys.meta_path.insert(0, _SkipWithoutCad())
