"""Structure, not convention: only the supervisor may reach the raw actuator interface."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RAW_ACCESS = re.compile(r"\bRobotIO\b|\b_io\b|\brs\.control\(")
ALLOWED = {
    "lowlevel/robot.py": "defines RobotIO",
    "lowlevel/safety.py": "SafeRobot wraps RobotIO behind the supervisor",
    "sysid/bench.py": "single-actuator bench tests, one clamped actuator and no robot",
}


def test_only_the_supervisor_builds_actuator_commands() -> None:
    offenders = []
    for folder in ("lowlevel", "skills", "mcp_server", "sysid", "tools", "sim"):
        for path in sorted((REPO / folder).rglob("*.py")):
            relative = path.relative_to(REPO).as_posix()
            if relative in ALLOWED or relative == "sim/actuator.py":
                continue
            if RAW_ACCESS.search(path.read_text()):
                offenders.append(relative)
    assert not offenders, (
        f"{offenders} reach the raw actuator interface. Send commands through lowlevel.safety.SafeRobot, "
        "which applies the safety limits. If a new bench tool truly needs raw access, list it in ALLOWED with the reason."
    )


CLAMP_WRITE = re.compile(r"\bDISCHARGE_VOLTAGE\b|\b_setup_frames\b")


def test_only_configure_sets_the_regen_clamp() -> None:
    offenders = [
        path.relative_to(REPO).as_posix()
        for folder in ("lowlevel", "skills", "mcp_server", "sysid", "tools", "sim", "kinebench")
        for path in sorted((REPO / folder).rglob("*.py"))
        if path.relative_to(REPO).as_posix() != "lowlevel/powerboard.py"
        and CLAMP_WRITE.search(path.read_text())
    ]
    assert not offenders, (
        f"{offenders} write the power board's regen clamp directly. Call lowlevel.powerboard.configure, which "
        "measures the input first: the bench setting on a full pack never stops dumping into the resistor."
    )


def test_limits_are_frozen() -> None:
    from dataclasses import FrozenInstanceError

    import pytest

    from lowlevel.safety import LIMITS

    with pytest.raises(FrozenInstanceError):
        LIMITS.max_tilt = 3.0  # type: ignore[misc]
