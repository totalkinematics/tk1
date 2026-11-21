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
    for folder in ("lowlevel", "skills", "mcp_server", "sysid", "tools", "sim", "kinebench"):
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


BUSES = re.compile(r"\.buses\b")
BUS_OWNERS = {
    "lowlevel/robot.py": "RobotIO, the one sender of actuator frames, and the start-up scan",
    "lowlevel/real.py": "opens and closes the CAN sockets and hands them to the scan",
    "sim/world.py": "the simulated hardware's own buses",
}
PROTOCOL = re.compile(r"^\s*(?:from|import)\s.*\brobstride\b", re.MULTILINE)
PROTOCOL_USERS = {
    "lowlevel/robot.py": "RobotIO encodes and decodes actuator frames",
    "sysid/bench.py": "single-actuator bench tests, one clamped actuator and no robot",
    "sim/actuator.py": "the simulated actuator answers the same frames",
}


def test_nothing_else_reaches_the_can_buses_or_imports_the_actuator_protocol() -> None:
    """Fable R4 R4-SW-5: the test above looks for three names. `hardware.buses[3].send(...)` with the protocol module
    imported under another name used none of them, and kinebench/ was not scanned at all."""
    offenders = []
    for folder in ("lowlevel", "skills", "mcp_server", "sysid", "tools", "sim", "kinebench"):
        for path in sorted((REPO / folder).rglob("*.py")):
            relative, text = path.relative_to(REPO).as_posix(), path.read_text()
            if BUSES.search(text) and relative not in BUS_OWNERS:
                offenders.append(f"{relative} touches hardware.buses")
            if PROTOCOL.search(text) and relative not in PROTOCOL_USERS:
                offenders.append(f"{relative} imports lowlevel.robstride")
    assert not offenders, (
        f"{offenders}. Actuator frames are built and sent only by lowlevel.robot.RobotIO, behind "
        "lowlevel.safety.SafeRobot. If a new file truly needs the buses or the protocol, list it above with the reason."
    )
    probe = "from lowlevel import robstride as wire\nhardware.buses[3].send(wire.enable(253, 31))\n"
    assert BUSES.search(probe) and PROTOCOL.search(probe), "the scan must see the case it was written for"
    assert not RAW_ACCESS.search(probe), "which the older scan does not"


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
