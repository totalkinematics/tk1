"""Where the `cad` extra is not installed, the tests that need it are skipped instead of failing at import.

The robot's computer installs with `uv sync --frozen --extra vision`: no CadQuery, so 22 test modules could not even be
collected there and `pytest` ran nothing, on the one machine where the Linux-only parts of the driver (SocketCAN, the
actuator lock, real-time scheduling) can be tested at all (Fable R4 R4-SW-9). The CAD modules import CadQuery at the
top, so the hook below skips whichever test module, or test, first reaches for a package of that extra.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

ROOT = str(Path(__file__).resolve().parent.parent)
CAD_EXTRA = ("cadquery", "ezdxf", "matplotlib", "pymupdf")
"""Import names of pyproject.toml's `cad` extra."""
MISSING = frozenset(name for name in CAD_EXTRA if importlib.util.find_spec(name) is None)
REQUIRE_CAD = "TK1_REQUIRE_CAD"
"""Set to 1 where the CAD tests must run, such as a workstation's gate: a missing `cad` package then stops the run at
the start. Without it, plain `pytest` skipped every CAD test module and exited 0 (Neon review 2026-12-02)."""
SKIP_REASON = f"uv sync --extra cad, or set {REQUIRE_CAD}=1 to make this an error"


def cad_problem(missing: frozenset[str], environ: Mapping[str, str]) -> str | None:
    """Why the run must stop: the `cad` extra is missing where `environ` asks for the CAD tests."""
    if missing and environ.get(REQUIRE_CAD, "") not in ("", "0"):
        return f"{REQUIRE_CAD} is set but the cad extra is missing ({', '.join(sorted(missing))}): uv sync --extra cad"
    return None


def pytest_configure(config: pytest.Config) -> None:
    problem = cad_problem(MISSING, os.environ)
    if problem:
        raise pytest.UsageError(problem)


def pytest_terminal_summary(terminalreporter) -> None:
    """Say how much a run without the `cad` extra left out, which -q's dots and s's do not."""
    skipped = [r for r in terminalreporter.stats.get("skipped", []) if SKIP_REASON in str(r.longrepr)]
    if skipped:
        terminalreporter.write_line(
            f"{len(skipped)} test(s) or module(s) skipped without the cad extra ({', '.join(sorted(MISSING))}): "
            + SKIP_REASON,
            yellow=True,
        )


class _SkipWithoutCad:
    """An import hook: this repository's code importing a missing `cad` package skips the test (or test module) that
    led there. Imports from installed libraries are left alone: some try an optional package and catch ImportError."""

    def find_spec(self, name: str, path=None, target=None):
        if name.partition(".")[0] in MISSING:
            frame = sys._getframe(1)
            while frame is not None and "importlib" in frame.f_code.co_filename:
                frame = frame.f_back
            if frame is not None and frame.f_code.co_filename.startswith(ROOT) and "/.venv/" not in frame.f_code.co_filename:
                pytest.skip(f"needs {name}: {SKIP_REASON}", allow_module_level=True)
        return None


if MISSING:
    sys.meta_path.insert(0, _SkipWithoutCad())


@pytest.fixture(autouse=True)
def _isolate_powerboard_key_cycle_state(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep every test's persistent key-cycle-owed record inside its own private temp dir (without polluting the
    test's own `tmp_path`) and model a live Linux `boot_id` UUID by default so tests exercise the real Ubuntu 24.04
    same-boot gate across both macOS and Linux (tests modeling non-Linux hosts unlink `powerboard.BOOT_ID_PATH`
    explicitly)."""
    from lowlevel import powerboard

    state_dir = tmp_path_factory.mktemp("powerboard_state")
    boot_file = state_dir / ".test-boot-id"
    boot_file.write_text("00000000-0000-4000-8000-000000000001\n", encoding="utf-8")
    monkeypatch.setattr(powerboard, "KEY_CYCLE_STATE", state_dir / "key-cycle-owed")
    monkeypatch.setattr(powerboard, "BOOT_ID_PATH", boot_file)
