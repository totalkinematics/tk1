"""C3 pin-hole gauging fallback switches (docs/build.md sections 4 and 8).

Single source of truth for switching any leg or wheel actuator output joint from the default 3-pin wet-set
dowel pattern to C3's 2-pin round+slot fallback. Flip a flag to True in `CONFIG` only when C3's pin-gauge check
finds tight actuator output pin holes, then rerun every command in `docs/build.md` section 1.
"""

from __future__ import annotations

from dataclasses import dataclass

_FLAG_NAMES = (
    "locate_hip_yaw",
    "locate_hip_roll",
    "locate_hip_pitch",
    "locate_knee",
    "locate_ankle_pitch",
    "locate_rs00",
)


@dataclass(frozen=True)
class C3Locate:
    """Per-joint C3 tight-hole fallback switches read by `cad/leg.py`, `cad/wheels.py`, and `cad/assembly.py`."""

    locate_hip_yaw: bool = False
    """RS02 hip yaw (L01): set True if C3 gauges output pin holes at 4.00-4.02 mm."""
    locate_hip_roll: bool = False
    """RS03 hip roll (L02): set True if C3 gauges output pin holes at 4.00-4.02 mm."""
    locate_hip_pitch: bool = False
    """RS03 hip pitch (L02, L05): set True if C3 gauges output pin holes at 4.00-4.02 mm."""
    locate_knee: bool = False
    """RS03 knee (L06, and L05 or distinct L16 when != locate_hip_pitch): set True for 4.00-4.02 mm holes."""
    locate_ankle_pitch: bool = False
    """RS06 ankle pitch (L06, L12): set True if C3 gauges output pin holes at 4.00-4.02 mm."""
    locate_rs00: bool = False
    """RS00 ankle roll & wheels (L13, L14, W06, W03, W04, W07): set True if clearance over 3 m6 is < 0.03 mm."""

    def __post_init__(self) -> None:
        for name in _FLAG_NAMES:
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise ValueError(f"C3Locate.{name} must be bool, got {value!r}")


CONFIG = C3Locate(
    locate_hip_yaw=False,
    locate_hip_roll=False,
    locate_hip_pitch=False,
    locate_knee=False,
    locate_ankle_pitch=False,
    locate_rs00=False,
)
"""Active C3 fallback configuration. Edit this single block after C3 pin gauging, then rerun docs/build.md section 1."""


def resolve(name: str, override: bool | None) -> bool:
    """Return `override` when explicitly supplied, else the live `CONFIG.<name>` flag (OPUS-R17-1)."""
    if name not in _FLAG_NAMES:
        raise ValueError(f"unknown C3 locate flag {name!r} (expected one of {_FLAG_NAMES})")
    if override is None:
        value = getattr(CONFIG, name)
        if not isinstance(value, bool):
            raise ValueError(f"cad.c3.CONFIG.{name} must be bool, got {value!r}")
        return value
    if not isinstance(override, bool):
        raise ValueError(f"{name} must be bool or None, got {override!r}")
    return override
