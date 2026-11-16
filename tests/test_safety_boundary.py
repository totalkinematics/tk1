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


def test_limits_are_frozen() -> None:
    from dataclasses import FrozenInstanceError

    import pytest

    from lowlevel.safety import LIMITS

    with pytest.raises(FrozenInstanceError):
        LIMITS.max_tilt = 3.0  # type: ignore[misc]
