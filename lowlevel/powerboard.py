"""RobStride power board on its own CAN bus (the CAN hub's fifth channel).

Source: power board manual V1.3, chapter 7. Identifier layout as for the actuators:
bits 28..24 type, 23..8 data area 2, 7..0 target address (the board's POWER_ID, 0xAA from the factory).

Two details the manual leaves ambiguous are settled at commissioning step C2: the byte order of the status
voltages (VOLTS_ORDER, one constant that C2 records from the raw log) and the scale of the total current in data
area 2 (taken as 0.01 A per count).
"""

from __future__ import annotations

import errno
import json
import math
import os
import stat
import struct
import sys
import tempfile
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
from pathlib import Path

from lowlevel.bus import Bus, BusError, Frame
from lowlevel.safety import BOARD_TRIP_FAULTS, LIMITS, _swapped_low_voltage, _swapped_volts
from spec.robot import Body

POWER_ID = 0xAA
HOST_ID = 0xFD
"""Host CAN address used in board-to-host replies (matching actuator replies in lowlevel.robstride)."""
ON, OFF = 0xA1, 0xA0
VOLTS_ORDER = "<H"
"""The byte order of the two voltages in a status frame: "<H" is low byte first, ">H" high byte first. The manual
gives low byte first for parameters (V1.3, page 15) and nothing for the status frame (page 10). C2 records it: with
48.0 V on the input, a status frame in C1's `power-raw` log begins `c0 12` for low byte first and `12 c0` for high.
Set it from that log before C7 fits the packs.

The parser used to try both orders and keep whichever gave 15 to 70 V. On a pack a high-first board would have misread
narrow byte-swap alias bands: 38.6 V read as 41 to 69 V, which clears the battery cut latch (Fable R4 R4-PW-3)."""
VOLTS_ORDER_VERIFIED = False
"""False until C2 checks `logs/power/c1_raw.csv` against a multimeter at 48.0 V and confirms `VOLTS_ORDER`.
While False, `Monitor` proves byte order per session from the first non-alias in-range frame (keeping
`voltage_untrusted=True` on byte-swap alias bands) and `discharge_setting(PowerSource.BENCH, ...)` refuses
unproven high-swap aliases. Once C2 sets this to True, every session starts proven so a resting pack in an alias
band is never refused."""
VOLTS_RANGE = (LIMITS.battery_min, LIMITS.battery_max)
"""Valid operating input range (15 to 70 V). A brownout, BMS trip, or supply hiccup may report below 15 V, so
sub-15 V frames neither prove VOLTS_ORDER nor latch it; with the wrong VOLTS_ORDER, 48.0 V reads 491.7 V."""
CURRENT_SLICE: tuple[int, int] = (8, 0xFFFF)
"""(bit_shift, bit_mask) of the Type 03 status frame's current field (0.01 A per count) inside the 29-bit CAN ID.
Set from C2's inspection of logs/power/c1_raw.csv:
  - 0x03____AA / 0x03____FD (POWER_ID in bits 0..7): (8, 0xFFFF) — bits 8..23 (default)
  - 0x03AA____ (POWER_ID in bits 16..23, manual V1.3 p. 10 header): (0, 0xFFFF) — bits 0..15
  - 0x03__FEAA (8-bit field in bits 16..23): (16, 0xFF)"""
POWER_CHANNEL = "can4"
"""Default SocketCAN interface for the power board (`config/robot.yaml`)."""


def _power_raw_hint(channel: str = POWER_CHANNEL) -> str:
    return f"sysid.bench power-raw --channel {channel}"
DEFAULT_KEY_CYCLE_STATE = Path("/var/lib/tk1/key-cycle-owed")
KEY_CYCLE_STATE = DEFAULT_KEY_CYCLE_STATE
"""Persistent record of an unacknowledged power-board setting write whose *_NEEDS_KEY_CYCLE flag is True.
Synchronous paths (`configure()`, `clamp_test()`, and `overcurrent_test()`) persist atomically BEFORE `WRITE_PARAM` /
`_setup_frames` go out so the obligation survives failed starts (e.g. SchedulingRefused or missing IMU), daemon
restarts, and `sysid.bench` writes; if a live board drops a pre-write `READ_PARAM` reply before those writes, they
surface a visible `readback_lost` warning (and `RealHardware` propagates startup losses into `Monitor.report()`).
`Monitor._read_reply()` runs asynchronously inside the control loop after `_send_bench_baseline()` / `_set_up_again()`
sends `READ_PARAM` and `WRITE_PARAM`, persisting once each pre-write `READ_PARAM` reply parses (and immediately after
`WRITE_PARAM` leaves the socket when a prior periodic verify read already proved a mismatch for that parameter, never
before `WRITE_PARAM` succeeds); replies lost past `READ_REPLY_TIMEOUT` leave that restart's obligation unknown and
surface a visible `readback_lost` warning in `Monitor.report()`. Cleared ONLY by `acknowledge_key_cycle()`
(`sysid.bench power-key-cycled`)."""
BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")
"""Linux kernel per-boot UUID; changes on every host reboot so `acknowledge_key_cycle()` can reject a same-boot
acknowledgement when the mini PC runs off the power board's 24 V output (docs/build.md section 12). When the PC stays
powered separately (Order-1 bench wall adapter in section 7/C1, or powered ahead of the key in section 8), pass
`--wait-cycle` (`wait_for_cycle=True`) to witness >= `KEY_CYCLE_MIN_SILENCE` s of board CAN silence instead."""
KEY_CYCLE_MIN_SILENCE = 5.0
"""Minimum continuous CAN silence (seconds) `witness_power_cycle()` requires when the PC stays powered across a key pull."""
READ_REPLY_TIMEOUT = 1.0
"""Seconds `Monitor` waits for in-flight `READ_PARAM` replies after `_set_up_again()` before dropping them so a
lost CAN frame or a mute board never deadlocks `stand`."""


class PowerSource(Enum):
    """What feeds the robot's battery input: the two packs, or the bench supply through the tether (build.md 12)."""

    PACK = "pack"
    BENCH = "bench"


FULL_CHARGE = {PowerSource.PACK: 50.4, PowerSource.BENCH: 48.0}
"""The full-charge voltage written to the board: 12S at 4.2 V per cell, and the LRS-600-48's factory 48.0 V."""
DUMP_START = 6.0
DUMP_STOP = 2.0
"""The board dumps regen into its resistor once the bus rises DUMP_START above the full-charge setting, and stops
only once it falls back under the setting plus DUMP_STOP."""
SUPPLY_LOWEST_TRIP = 55.2
"""The LRS-600-48's overvoltage trip lies anywhere from 55.2 to 64.8 V, and latches (Mean Well datasheet, 2025-09-12)."""
BENCH_MAX_INPUT = FULL_CHARGE[PowerSource.BENCH] + DUMP_STOP - 1.0
"""Above this input the bench setting is refused: whatever holds the input there, such as a full pack, could keep
the bus above the dump's stop point, and the resistor would dump for as long as the pack lasts."""


PACK_LOW = LIMITS.battery_low
"""Below this `clear_faults` leaves motor power off. The limit itself lives in lowlevel.safety."""
PACK_HIGH = LIMITS.battery_overvoltage
"""Above this `power_on` leaves motor power off (actuators are rated to 60 V). The limit lives in lowlevel.safety."""
THERMAL_FAULTS = frozenset({"board overtemperature", "power chip overtemperature"})
"""Live board thermal faults that clearing faults cannot cool: motor power stays off until the board cools."""


class PowerSetupRefused(RuntimeError):
    """The configured power source does not match what the board measures. The safe setting was written anyway."""

    def __init__(self, message: str, *, readback_lost: str | None = None) -> None:
        super().__init__(message)
        self.readback_lost = readback_lost


class PowerSetupFailed(BusError):
    """A power-board CAN command hit `BusError` after one or more settings may already have been written."""

    def __init__(
        self,
        message: str,
        *,
        readback_lost: str | None = None,
        write_sent: bool = False,
    ) -> None:
        super().__init__(message)
        self.readback_lost = readback_lost
        self.write_sent = write_sent


class PowerStartupFailed(RuntimeError):
    """Hardware startup failed after `powerboard.configure()` sent blind writes with lost pre-write read-back."""

    def __init__(self, message: str, *, readback_lost: str) -> None:
        super().__init__(message)
        self.readback_lost = readback_lost


def readback_lost_of(error: BaseException) -> str | None:
    """Return the typed `readback_lost` warning carried by a power-board setup/startup exception, if any."""
    if isinstance(error, (PowerSetupRefused, PowerSetupFailed, PowerStartupFailed)):
        return error.readback_lost
    return None


class Type(IntEnum):
    CONTROL = 1
    QUERY = 2
    STATUS = 3
    BRANCH_CURRENTS = 4
    VERSION = 5
    AUTO_REPORT = 6
    READ_PARAM = 7
    WRITE_PARAM = 8


class Param(IntEnum):
    REMOTE_CONTROL = 0x6004
    """1 disables the board's own RF remote, 0 enables it."""
    POWER_ID = 0x6006
    OVERCURRENT = 0x8001
    DISCHARGE_VOLTAGE = 0x8003
    """The pack's full-charge voltage. The board dumps into its resistor above this plus 6 V, and stops at plus 2 V."""
    REPORT_INTERVAL = 0x8004


FAULTS = (
    "power chip overcurrent",
    "power chip overtemperature",
    "board overtemperature",
    "sampled overcurrent",
    "input overvoltage",
    "input undervoltage",
    "motor bus overvoltage",
    "motor bus undervoltage",
    "24 V overvoltage",
    "24 V undervoltage",
    "12 V overvoltage",
    "12 V undervoltage",
    "branch overcurrent",
    "current sensor fault",
    "soft start fault",
)


@dataclass(frozen=True)
class Status:
    battery_voltage: float
    motor_voltage: float
    current: float
    temperature: float
    motor_power_on: bool
    faults: tuple[str, ...]


def _frame(kind: Type, data: bytes, target: int = POWER_ID) -> Frame:
    return Frame((kind << 24) | target, data.ljust(8, b"\x00"))


def control(
    motor_power: bool,
    rail_12v: bool = True,
    rail_24v: bool = True,
    clear_faults: bool = False,
    restart: bool = False,
) -> Frame:
    """Byte 3 restarts the board, byte 4 clears its faults. Which of them ends a latched stop is learnt at C1."""
    flag = lambda on: ON if on else OFF  # noqa: E731
    return _frame(
        Type.CONTROL,
        bytes([flag(rail_12v), flag(motor_power), flag(rail_24v), flag(restart), flag(clear_faults)]),
    )


def query_status() -> Frame:
    return _frame(Type.QUERY, b"\x00")


def query_branch_currents() -> Frame:
    return _frame(Type.QUERY, b"\xca")


def auto_report(on: bool) -> Frame:
    return _frame(Type.AUTO_REPORT, bytes([1 if on else 0]))


FLOAT_PARAMS = (Param.OVERCURRENT, Param.DISCHARGE_VOLTAGE, Param.REPORT_INTERVAL)
"""Parameters the board holds as a 32-bit float. The others are whole numbers."""


def write_param(param: Param, value: float | int) -> Frame:
    if param in FLOAT_PARAMS:
        packed = struct.pack("<f", float(value))
    else:
        packed = struct.pack("<I", int(value))
    return _frame(Type.WRITE_PARAM, struct.pack("<H2x", param) + packed)


def read_param(param: Param) -> Frame:
    return _frame(Type.READ_PARAM, struct.pack("<H", param))


def is_finite_number(value: object) -> bool:
    """Return True when `value` is a finite int or float (rejecting booleans, NaN, Inf, and int->float overflow)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant {token!r}")


OVERCURRENT_RANGE = (10.0, 80.0)
"""Amps the board accepts for its branch overcurrent trip, 0x8001 (manual V1.3, page 16). It ships at the top."""


def param_reply_frame(param: Param, value: float | int) -> Frame:
    """The reply frame the board sends for `read_param(param)`. Used by tests."""
    if param in FLOAT_PARAMS:
        packed = struct.pack("<f", float(value))
    else:
        packed = struct.pack("<I", int(value))
    return Frame((Type.READ_PARAM << 24) | (POWER_ID << 8) | HOST_ID, struct.pack("<H2x", param) + packed)


def _decode_param_reply(frame: Frame, param: Param) -> tuple[bool, float | int | None]:
    """Decode a board-to-host `READ_PARAM` reply for `param` without range/finiteness filtering.

    Returns `(True, raw_value)` for a matching board reply and `(False, None)` for non-matching frames or local
    SocketCAN loopback echoes targeting `POWER_ID`."""
    if frame.can_id >> 24 != Type.READ_PARAM or len(frame.data) < 8:
        return False, None
    if (frame.can_id & 0xFF) == POWER_ID:
        return False, None
    if struct.unpack_from("<H", frame.data)[0] != param:
        return False, None
    if param in FLOAT_PARAMS:
        return True, struct.unpack_from("<f", frame.data, 4)[0]
    return True, struct.unpack_from("<I", frame.data, 4)[0]


def _is_valid_param_value(param: Param, value: float | int) -> bool:
    if param in FLOAT_PARAMS:
        if not math.isfinite(value):
            return False
        if param is Param.DISCHARGE_VOLTAGE:
            return VOLTS_RANGE[0] <= value <= VOLTS_RANGE[1]
        if param is Param.OVERCURRENT:
            return OVERCURRENT_RANGE[0] <= value <= OVERCURRENT_RANGE[1]
        if param is Param.REPORT_INTERVAL:
            return value > 0.0
        return True
    if param is Param.REMOTE_CONTROL:
        return value in (0, 1)
    if param is Param.POWER_ID:
        return 1 <= value <= 0xFF
    return True


def is_valid_discharge_voltage(value: float | int) -> bool:
    """Return True when a decoded `0x8003` readback is finite and inside `VOLTS_RANGE`."""
    return _is_valid_param_value(Param.DISCHARGE_VOLTAGE, value)


def is_valid_overcurrent(value: float | int) -> bool:
    """Return True when a decoded `0x8001` readback is finite and inside `OVERCURRENT_RANGE`."""
    return _is_valid_param_value(Param.OVERCURRENT, value)


def _record_stored(param: Param, stored: float | int | None) -> float | None:
    """Return `float(stored)` only when `stored` is finite and within `param`'s valid range; otherwise None so
    `record_key_cycle_owed()` omits `"stored"` from strict RFC-8259 JSON instead of writing NaN/out-of-range values."""
    return float(stored) if stored is not None and _is_valid_param_value(param, stored) else None


def _format_stored_value(param: Param, stored: float | int) -> str:
    """Format a decoded pre-write register value for key-cycle refusal text, flagging non-finite or OOR replies."""
    if not is_finite_number(stored):
        return f"{stored!r} (invalid/non-finite)"
    val = float(stored)
    if param is Param.DISCHARGE_VOLTAGE:
        text = f"{val:.1f} V"
    elif param is Param.OVERCURRENT:
        text = f"{val:g} A"
    else:
        text = repr(stored)
    if not _is_valid_param_value(param, stored):
        return f"{text} (out of range)"
    return text


def _readback_lost_message(
    params: Iterable[Param], when: str, *, sticky: bool = True, channel: str = POWER_CHANNEL
) -> str:
    codes = ", ".join(f"0x{int(param):04x}" for param in sorted(set(params)))
    tail = "; this warning stays until `tk1-daemon` is restarted" if sticky else ""
    return (
        f"power board did not answer setting read-back ({codes}) {when}: "
        f"key-cycle obligation is unknown; run `sysid.bench power-read-clamp --channel {channel}` "
        f"or pull the XT90-S key for 5 s if a setting may have changed{tail}"
    )


def parse_param(frame: Frame, param: Param) -> float | int | None:
    """The value in the board's reply to `read_param(param)`: the index in bytes 0 to 1 and the data in bytes 4 to 7,
    low byte first, as the manual shows it (V1.3, page 15) and as a write is laid out. Decoded as `write_param` packs
    that parameter.

    Rejects outgoing `read_param()` requests echoed over local SocketCAN loopback (bits 7..0 targeting `POWER_ID`),
    non-finite float payloads (e.g. 0xFFFFFFFF erased flash -> NaN), and out-of-range values as None. C1's
    `power-raw` log records the real reply CAN ID and layout."""
    matched, value = _decode_param_reply(frame, param)
    if not matched or value is None or not _is_valid_param_value(param, value):
        return None
    return value


def overcurrent_setting(body: Body) -> float:
    """The branch overcurrent trip for the body the daemon found. Both figures live in lowlevel.safety. The wheeled
    base takes the legs' figure: the same top half plus two drive actuators, and no measurement of its own."""
    return LIMITS.branch_overcurrent_legs if body.floating else LIMITS.branch_overcurrent_stand


def _setup_frames(full_charge: float, overcurrent: float) -> list[Frame]:
    """Sent at start and after the board restarts: set the regen clamp and the branch overcurrent trip, disable the
    board's RF remote, stream status."""
    low, high = OVERCURRENT_RANGE
    if not low <= overcurrent <= high:
        raise ValueError(f"the board takes a branch overcurrent trip of {low:g} to {high:g} A, not {overcurrent:g}")
    return [
        write_param(Param.DISCHARGE_VOLTAGE, full_charge),
        write_param(Param.OVERCURRENT, overcurrent),
        write_param(Param.REMOTE_CONTROL, 1),
        auto_report(True),
    ]


def swapped_low_voltage(volts: float, limit: float = PACK_LOW) -> float | None:
    """Return the byte-swapped 16-bit centivolt reading when it falls below `limit`, or None."""
    return _swapped_low_voltage(volts, limit)


def _volts_order_explains(volts: float) -> bool:
    """True when `volts` is outside `VOLTS_RANGE` and swapping the two bytes of its 16-bit status encoding lands inside
    `VOLTS_RANGE`.

    Because byte-symmetric readings (0.00 V = 0x0000, 655.35 V = 0xFFFF, 2.57 V = 0x0101, 12.85 V = 0x0505,
    87.38 V = 0x2222, ...) swap to themselves, every byte-symmetric out-of-range value, non-finite or out-of-uint16
    value, and reading whose swap stays outside `VOLTS_RANGE` (e.g. 0.01 V <-> 2.56 V) returns False."""
    if VOLTS_RANGE[0] <= volts <= VOLTS_RANGE[1]:
        return False
    swapped = _swapped_volts(volts)
    return swapped is not None and VOLTS_RANGE[0] <= swapped <= VOLTS_RANGE[1]


def _volts_order_latch_oor(volts: float) -> bool:
    """True when `volts` is above `VOLTS_RANGE[1]` (impossible for any real supply, pack, or brownout ramp on this
    robot) and byte-swapping lands inside `VOLTS_RANGE`: safe session-level `VOLTS_ORDER` latch evidence that never
    false-latches a correctly ordered board during a real sub-15 V brownout, pre-charge ramp, or supply hiccup."""
    return volts > VOLTS_RANGE[1] and _volts_order_explains(volts)


def _is_volts_order_alias(volts: float) -> bool:
    """True when an in-range `volts` reading could also be produced by a wrong `VOLTS_ORDER` from any real input in
    `0..VOLTS_RANGE[1]` (covering both 15..70 V pack/supply bands and sub-15 V inputs such as a decaying/browned-out
    rail or BMS trip). Only a reading whose byte-swapped value exceeds `VOLTS_RANGE[1]` (impossible > 70 V, e.g.
    48.00 V <-> 491.70 V, 46.00 V <-> 635.05 V, 49.00 V <-> 92.35 V) proves `VOLTS_ORDER`."""
    if not VOLTS_RANGE[0] <= volts <= VOLTS_RANGE[1]:
        return False
    swapped = _swapped_volts(volts)
    assert swapped is not None
    return swapped <= VOLTS_RANGE[1]


def _is_bench_high_swap_alias(volts: float) -> bool:
    """True when an in-range `<= BENCH_MAX_INPUT` reading could be a byte-swapped `> BENCH_MAX_INPUT` input
    (`BENCH_MAX_INPUT < swapped <= VOLTS_RANGE[1]`, e.g. a full 51.38 V 12S pack `0x1412` decoded in `<H` as
    `46.28 V`, or `56.50 V` as `46.30 V`)."""
    if not VOLTS_RANGE[0] <= volts <= BENCH_MAX_INPUT:
        return False
    swapped = _swapped_volts(volts)
    assert swapped is not None
    return BENCH_MAX_INPUT < swapped <= VOLTS_RANGE[1]


def _bench_high_alias_refusal(input_volts: float, channel: str) -> tuple[float, str]:
    swapped = _swapped_volts(input_volts)
    assert swapped is not None
    full_charge = FULL_CHARGE[PowerSource.PACK]
    hint = _power_raw_hint(channel)
    return full_charge, (
        f"power_source is bench, and the input reads {input_volts:.1f} V, which matches a byte-swapped "
        f"{swapped:.1f} V input (above {BENCH_MAX_INPUT:.1f} V) before VOLTS_ORDER is confirmed ({VOLTS_ORDER!r}): "
        f"using the pack setting ({full_charge:.1f} V). Read the first two data bytes of a status frame from "
        f"`{hint}` and set VOLTS_ORDER / VOLTS_ORDER_VERIFIED (docs/build.md, C2), or set power_source: pack"
    )


def discharge_setting(
    source: PowerSource,
    input_volts: float | None,
    *,
    channel: str = POWER_CHANNEL,
    volts_order_verified: bool | None = None,
) -> tuple[float, str | None]:
    """The full-charge value to write for `source` at the measured input, and the reason to refuse, if any.

    The pack setting is the fallback whenever the bench setting cannot be trusted: on the supply it only risks
    latching the supply off when an arm brakes, while the bench setting on a full pack never stops dumping.
    """
    if input_volts is not None and not VOLTS_RANGE[0] <= input_volts <= VOLTS_RANGE[1]:
        # Checked for the packs too: decoded wrongly, a flat pack reads hundreds of volts and nothing cuts it (Neon
        # review 2026-12-02, M9 #16). Blame VOLTS_ORDER only when swapping the 16-bit status bytes lands inside
        # VOLTS_RANGE; byte-symmetric or non-swap-explainable values (0.0 V, 0xFFFF, 0x0001, NaN) are telemetry faults.
        full_charge = FULL_CHARGE[PowerSource.PACK]
        hint = _power_raw_hint(channel)
        if _volts_order_explains(input_volts):
            return full_charge, (
                f"the input reads {input_volts:.1f} V, which no supply on this robot makes: the status frame's voltages "
                f"are probably not in the byte order lowlevel.powerboard.VOLTS_ORDER names ({VOLTS_ORDER!r}). Read the "
                f"first two data bytes of a status frame from `{hint}` and set it (docs/build.md, C2)"
            )
        return full_charge, (
            f"the input reads {input_volts:.1f} V (outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V): "
            f"using the pack setting ({full_charge:.1f} V). Check the power-board CAN link, 120 ohm "
            f"termination, and power-board telemetry (`{hint}`)"
        )
    if source is PowerSource.PACK:
        return FULL_CHARGE[PowerSource.PACK], None
    if input_volts is None:
        return FULL_CHARGE[PowerSource.PACK], (
            "no status from the power board, so the bench setting cannot be checked against a fitted pack. "
            "Check the power board's CAN channel and its 120 ohm DIP"
        )
    if input_volts > BENCH_MAX_INPUT:
        return FULL_CHARGE[PowerSource.PACK], (
            f"power_source is bench, but the input reads {input_volts:.1f} V: a pack is fitted, or the supply is "
            "set above 48 V. Pull the packs and leave the supply at 48.0 V, or set power_source: pack"
        )
    order_verified = VOLTS_ORDER_VERIFIED if volts_order_verified is None else volts_order_verified
    if not order_verified and _is_bench_high_swap_alias(input_volts):
        return _bench_high_alias_refusal(input_volts, channel)
    return FULL_CHARGE[PowerSource.BENCH], None


DRAIN_CALLS = 16
"""Receive calls a read makes to empty the queue before it asks: one returns at most RECEIVE_MAX frames (M7), and a
2 s wait at 200 reports a second queues 400."""


def _drain(bus: Bus) -> None:
    """Drop what is queued: until a receive comes back empty and says it emptied the socket, at most DRAIN_CALLS of
    them. A receive that read RECEIVE_MAX error or remote frames returns nothing with more queued behind them
    (Neon re-check 2026-12-02, tk1-control-3 R3-3)."""
    for _ in range(DRAIN_CALLS):
        if not bus.receive() and not getattr(bus, "more", False):
            return


def read_status(
    bus: Bus, now: Callable[[], float], sleep: Callable[[float], None], timeout: float = 1.0
) -> Status | None:
    """Ask the board for its status and wait up to `timeout` seconds for it.

    What is already queued is dropped first and the newest status of a batch is the one returned: at 200 reports a
    second, a read after power-restart's 2 s wait returned the oldest of 400, from before the restart, and power-clear
    told the operator to pull the key when motor power was on (Neon review 2026-12-02, M9)."""
    _drain(bus)
    bus.send(query_status())
    deadline = now() + timeout
    while now() < deadline:
        newest = None
        for frame in bus.receive():
            status = parse_status(frame)
            if status is not None:
                newest = status
        if newest is not None:
            return newest
        sleep(0.01)
    return None


def read_setting(
    bus: Bus,
    param: Param,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    timeout: float = 1.0,
    *,
    validate: bool = True,
) -> float | int | None:
    """One stored parameter as the board reports it, or None without a reply. It only reads. A reply queued from an
    earlier read is dropped first, as read_status drops old reports."""
    _drain(bus)
    bus.send(read_param(param))
    deadline = now() + timeout
    while now() < deadline:
        for frame in bus.receive():
            if validate:
                value = parse_param(frame, param)
                if value is not None:
                    return value
            else:
                matched, raw = _decode_param_reply(frame, param)
                if matched:
                    return raw
        sleep(0.01)
    return None


def read_discharge_voltage(
    bus: Bus,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    timeout: float = 1.0,
    *,
    validate: bool = True,
) -> float | None:
    """The full-charge voltage the regen clamp is set to, as the board reports it, or None without a reply."""
    return read_setting(bus, Param.DISCHARGE_VOLTAGE, now, sleep, timeout, validate=validate)


CLAMP_TEST_FULL_CHARGE = 45.0
"""C1's test value: the board dumps above 51 V and stops at 47 V, so trimming the bench supply from 48 to 52 V
starts a dump only if the write took, and the bench setting (dump from 54.0 V) would not."""


@dataclass(frozen=True)
class ClampTest:
    written: float
    read_back: float | None
    readback_lost: str | None = None

    @property
    def took(self) -> bool:
        return is_finite_number(self.read_back) and math.isclose(float(self.read_back), self.written, abs_tol=0.05)


def clamp_test(
    bus: Bus,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    *,
    state_file: Path | None = None,
    channel: str = POWER_CHANNEL,
) -> ClampTest:
    """C1's discriminating test, on the bench supply only: write CLAMP_TEST_FULL_CHARGE and read it back.

    Refuses, writing nothing, unless the input reads as the bench supply: with a pack fitted, a dump from 51 V sits
    inside the regen range. Afterwards `power-setup --source bench` writes the bench setting again.
    """
    status = read_status(bus, now, sleep)
    _, refused = discharge_setting(PowerSource.BENCH, None if status is None else status.battery_voltage, channel=channel)
    if refused is not None:
        raise PowerSetupRefused(refused)
    stored = read_discharge_voltage(bus, now, sleep, validate=False)
    path = _resolve_state_file(state_file)
    snap = _snapshot_state(path, channel=channel)
    owed = key_cycle_owed(stored, CLAMP_TEST_FULL_CHARGE, channel=channel)
    clamp_rec = (
        (_record_stored(Param.DISCHARGE_VOLTAGE, stored), CLAMP_TEST_FULL_CHARGE, owed)
        if owed is not None and stored is not None
        else _stale_record_reason(Param.DISCHARGE_VOLTAGE, snap[1], stored, CLAMP_TEST_FULL_CHARGE, channel=channel)
    )
    if clamp_rec is not None:
        record_key_cycle_owed(clamp=clamp_rec, state_file=state_file, channel=channel)
    try:
        bus.send(write_param(Param.DISCHARGE_VOLTAGE, CLAMP_TEST_FULL_CHARGE))
    except BusError:
        if clamp_rec is not None:
            _restore_state(path, snap)
        raise
    sleep(0.1)
    lost = (
        _readback_lost_message((Param.DISCHARGE_VOLTAGE,), "before test write", sticky=False, channel=channel)
        if stored is None and CLAMP_NEEDS_KEY_CYCLE
        else None
    )
    try:
        read_back = read_discharge_voltage(bus, now, sleep, validate=False)
    except BusError as error:
        raise PowerSetupFailed(str(error), readback_lost=lost, write_sent=True) from error
    return ClampTest(CLAMP_TEST_FULL_CHARGE, read_back, lost)


OVERCURRENT_TEST = OVERCURRENT_RANGE[0]
"""C1's test value, the lowest the board takes and far from the 80 A it ships with."""


def overcurrent_test(
    bus: Bus,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    *,
    state_file: Path | None = None,
    channel: str = POWER_CHANNEL,
) -> ClampTest:
    """C1, board alone: write OVERCURRENT_TEST to the branch overcurrent trip (0x8001) and read it back.

    This checks register write/read-back only (and `power-read-clamp` after a key cycle checks retention), not
    whether or when the trip enforces on a live branch load; act-timing is unverified until RobStride or C1's
    >10 A branch-load test confirms 0x8001 directly (mandatory before packs if 0x8001 reads back 80 A).
    `power-setup` then writes the robot's value."""
    stored = read_setting(bus, Param.OVERCURRENT, now, sleep, validate=False)
    path = _resolve_state_file(state_file)
    snap = _snapshot_state(path, channel=channel)
    owed = trip_cycle_owed(stored, OVERCURRENT_TEST, channel=channel)
    trip_rec = (
        (_record_stored(Param.OVERCURRENT, stored), OVERCURRENT_TEST, owed)
        if owed is not None and stored is not None
        else _stale_record_reason(Param.OVERCURRENT, snap[1], stored, OVERCURRENT_TEST, channel=channel)
    )
    if trip_rec is not None:
        record_key_cycle_owed(trip=trip_rec, state_file=state_file, channel=channel)
    try:
        bus.send(write_param(Param.OVERCURRENT, OVERCURRENT_TEST))
    except BusError:
        if trip_rec is not None:
            _restore_state(path, snap)
        raise
    sleep(0.1)
    lost = (
        _readback_lost_message((Param.OVERCURRENT,), "before test write", sticky=False, channel=channel)
        if stored is None and TRIP_NEEDS_KEY_CYCLE
        else None
    )
    try:
        read_back = read_setting(bus, Param.OVERCURRENT, now, sleep, validate=False)
    except BusError as error:
        raise PowerSetupFailed(str(error), readback_lost=lost, write_sent=True) from error
    return ClampTest(OVERCURRENT_TEST, read_back, lost)


class StopActive(RuntimeError):
    """A stop control is still active, or its state is unknown, so motor power was not asked for."""


STOP_ACTIVE = "the e-stop is pressed, the transmitter is off or not at run, or the stop state is unknown"


class ResistorHot(StopActive):
    """The stops are released and the dump resistor's cutoff 1 is what holds motor power off. A stop check raises
    this instead of answering False, so the refusal names the cutoff and not two stops that are both released (Fable
    R4 R4-PW-9)."""

    def __init__(self) -> None:
        super().__init__(
            "the e-stop is released and the transmitter is at run, but the dump resistor's thermal cutoff 1 reads "
            "open: the resistor is hot, or the cutoff's lead to the bridge's GPIO 6 is open or not fitted yet (C3b "
            "wires it). Let the resistor cool or close the lead, then run it again"
        )


class PowerRefused(RuntimeError):
    """The board's live voltage or fault state makes switching motor power on unsafe; nothing was sent."""


class PackLow(PowerRefused):
    """The pack reads too low to stand on, so motor power was not asked for."""


def power_on(
    bus: Bus,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    *,
    stops_released: Callable[[], bool],
    clear_faults: bool = False,
    restart: bool = False,
    settle: float = 0.5,
    channel: str = POWER_CHANNEL,
    volts_order_verified: bool | None = None,
) -> Status | None:
    """Switch motor power on, clearing the board's faults or restarting it if asked, then read its status. Every
    command that switches motor power on comes through here: power-vmbus on and power-restart skipped the flat-pack
    check power-clear had (Neon review 2026-12-02, M9).

    `stops_released` must say the e-stop is released and the RC transmitter is on and at run; otherwise this raises
    StopActive. It is asked before anything is sent, and again immediately before the power frame: the status read
    between them can take a second, and a stop pressed in it let the frame out (M9). A check that can tell a hot dump
    resistor from a stop raises ResistorHot itself. It has no default, so no caller switches motor power on without
    checking the stops. The board may refuse during a stop on its own, but that is unverified, and this is the
    operator's gate in front of it.
    """
    if not stops_released():
        raise StopActive(STOP_ACTIVE)
    before = read_status(bus, now, sleep)
    if before is not None:
        if not VOLTS_RANGE[0] <= before.battery_voltage <= VOLTS_RANGE[1]:
            # A wrong VOLTS_ORDER reads a flat pack as hundreds of volts, past the flat-pack check (tk1-control-3 R3-5),
            # while byte-symmetric or non-swap-explainable values (0.0 V, 0xFFFF, 0x0001) indicate a telemetry/link fault.
            if _volts_order_explains(before.battery_voltage):
                raise PackLow(
                    f"the pack reads {before.battery_voltage:.1f} V, outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V: "
                    "the board's voltage is not being read right (VOLTS_ORDER). Motor power stays off"
                )
            raise PackLow(
                f"the pack reads {before.battery_voltage:.1f} V, outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V: "
                f"check the power-board CAN link, 120 ohm termination, and power-board telemetry (`{_power_raw_hint(channel)}`). "
                "Motor power stays off"
            )
        if before.battery_voltage < PACK_LOW:
            # The daemon switches motor power off on a flat pack and its latch dies with the daemon, so the board's own
            # reading decides here (Fable R3 R3-SW-8). A board that gives no status is not refused: nothing is known.
            raise PackLow(
                f"the pack reads {before.battery_voltage:.1f} V, under {PACK_LOW:.1f} V: motor power stays off. Pull the "
                "XT90-S key and charge both packs (docs/build.md section 11)"
            )
    if not stops_released():
        raise StopActive(STOP_ACTIVE)
    if before is not None:
        order_verified = (
            VOLTS_ORDER_VERIFIED or getattr(stops_released, "volts_order_verified", False) is True
            if volts_order_verified is None
            else volts_order_verified
        )
        if not order_verified:
            swapped = swapped_low_voltage(before.battery_voltage, PACK_LOW)
            if swapped is not None:
                raise PackLow(
                    f"the pack reads {before.battery_voltage:.1f} V, which matches a byte-swapped {swapped:.1f} V "
                    f"input (under {PACK_LOW:.1f} V) before VOLTS_ORDER is confirmed ({VOLTS_ORDER!r}): motor power "
                    f"stays off. Read the first two data bytes of a status frame from `{_power_raw_hint(channel)}` "
                    "and set VOLTS_ORDER / VOLTS_ORDER_VERIFIED (docs/build.md, C2), or charge both packs"
                )
        if before.battery_voltage > PACK_HIGH:
            # Above regen dump onset and below the 60 V actuator rating: never energize motor power into overvoltage (NEON-R1-7).
            raise PowerRefused(
                f"the input reads {before.battery_voltage:.1f} V, above the {PACK_HIGH:.1f} V overvoltage limit "
                "(actuators are rated to 60 V): motor power stays off. Check the bench supply or pack"
            )
        hot_faults = [fault for fault in before.faults if fault in THERMAL_FAULTS]
        if hot_faults:
            raise PowerRefused(
                f"the power board reports {', '.join(hot_faults)}: motor power stays off until the board cools"
            )
        if not clear_faults:
            trip_faults = [fault for fault in before.faults if fault in BOARD_TRIP_FAULTS]
            if trip_faults:
                raise PowerRefused(
                    f"the power board has active fault(s) ({', '.join(trip_faults)}): motor power stays off. "
                    "Resolve the fault and use power-clear if safe"
                )
    bus.send(control(motor_power=True, clear_faults=clear_faults, restart=restart))
    sleep(settle)
    return read_status(bus, now, sleep)


def clear_faults(
    bus: Bus,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    *,
    stops_released: Callable[[], bool],
    settle: float = 0.5,
    channel: str = POWER_CHANNEL,
    volts_order_verified: bool | None = None,
) -> Status | None:
    """Ask the board to clear its faults and switch motor power back on, then read its status, through power_on.

    The manual calls an e-stop unrecoverable without reapplying input power. Whether this frame restores the branches
    anyway is learnt at commissioning step C1; the status returned says which.
    """
    return power_on(
        bus,
        now,
        sleep,
        stops_released=stops_released,
        clear_faults=True,
        settle=settle,
        channel=channel,
        volts_order_verified=volts_order_verified,
    )


CLAMP_TOLERANCE = 0.05
"""Volts by which a stored full-charge setting may differ from the wanted one and still count as the same."""
CLAMP_NEEDS_KEY_CYCLE = True
"""True until C1's clamp test (outcomes (a)/(b)) shows 0x8003 writes act at once without a key cycle."""
TRIP_NEEDS_KEY_CYCLE = True
"""True until 0x8001 immediate act-timing is proven on its own (by RobStride or C1's >10 A branch-load test).
Only keep True when 0x8001 persists across power-off (reads back 10 A in C1); on a volatile 0x8001 board
(reverts to 80 A at power-off), pulling the key resets 0x8001 in an infinite loop — prove immediate act-timing
before any pack session and set False."""


def key_cycle_owed(stored: float | None, wanted: float, *, channel: str = POWER_CHANNEL) -> str | None:
    """What to tell the operator when the board held `stored` before `wanted` was written, or None if they agree.

    The board's newer manual says parameter writes act after a power cycle; whether this board's do is C1's clamp
    test. Until C1 shows they act at once, a changed setting may leave the old clamp acting: bench after pack clamps
    from 56.4 V, above the bench supply's lowest overvoltage trip. A read with no reply is unknown, not changed: the
    reply's layout is itself unmeasured until C1, and a refusal keyed on it could never clear. Non-finite or
    out-of-range replies (e.g. 0xFFFFFFFF erased flash) count as provably mismatched with `wanted`.
    """
    if not CLAMP_NEEDS_KEY_CYCLE or stored is None:
        return None
    if _is_valid_param_value(Param.DISCHARGE_VOLTAGE, stored) and abs(float(stored) - wanted) <= CLAMP_TOLERANCE:
        return None
    desc = _format_stored_value(Param.DISCHARGE_VOLTAGE, stored)
    return (
        f"the power board's full-charge setting was {desc} and {wanted:.1f} V was written (regen dump from "
        f"{wanted + DUMP_START:.1f} V). The old clamp may act until the board is power-cycled: shut the PC down and "
        f"pull the XT90-S key for 5 s, then run `sysid.bench power-key-cycled --channel {channel}` after reboot (or on the "
        f"Order-1 wall-powered bench PC, start `sysid.bench power-key-cycled --channel {channel} --wait-cycle` and pull the "
        "key for 5 s while it watches CAN; docs/build.md section 12)"
    )


def trip_cycle_owed(stored: float | None, wanted: float, *, channel: str = POWER_CHANNEL) -> str | None:
    """As key_cycle_owed, for the branch overcurrent trip (0x8001): the board held `stored` before `wanted` was
    written. Controlled independently by TRIP_NEEDS_KEY_CYCLE so deleting only the clamp half in C1 outcomes (a)/(b)
    keeps this warning active when 0x8001 persists (10 A read-back), while allowing it to be disabled once 0x8001's
    immediate act-timing is proven on its own (required before packs on a volatile 80 A board to avoid a boot loop)."""
    if not TRIP_NEEDS_KEY_CYCLE or stored is None:
        return None
    if _is_valid_param_value(Param.OVERCURRENT, stored) and abs(float(stored) - wanted) <= CLAMP_TOLERANCE:
        return None
    desc = _format_stored_value(Param.OVERCURRENT, stored)
    return (
        f"the power board's branch overcurrent trip was {desc} and {wanted:g} A was written. The old trip may "
        "act until the board is power-cycled: shut the PC down and pull the XT90-S key for 5 s, then run "
        f"`sysid.bench power-key-cycled --channel {channel}` after reboot (or on the Order-1 wall-powered bench PC, start "
        f"`sysid.bench power-key-cycled --channel {channel} --wait-cycle` and pull the key for 5 s while it watches CAN; "
        "docs/build.md section 12)"
    )


def _resolve_state_file(state_file: Path | None = None) -> Path:
    if state_file is not None:
        return state_file
    if KEY_CYCLE_STATE != DEFAULT_KEY_CYCLE_STATE:
        return KEY_CYCLE_STATE
    if KEY_CYCLE_STATE.parent.is_dir() or sys.platform == "linux":
        return KEY_CYCLE_STATE
    return Path(tempfile.gettempdir()) / "tk1-key-cycle-owed"


def _corrupt_recovery_hint(channel: str = POWER_CHANNEL) -> str:
    return (
        "to recover: on the wall-powered bench PC (or whenever the PC stays powered across a key pull), start "
        f"`sysid.bench power-key-cycled --channel {channel} --wait-cycle --reset-corrupt` and pull the XT90-S key for 5 s "
        "while it watches CAN; on the robot (PC powered by the board's 24 V rail), run "
        f"`sysid.bench power-key-cycled --channel {channel} --reset-corrupt` to stage a clean pending record, then shut the PC "
        f"down, pull the XT90-S key for 5 s, reboot, and run `sysid.bench power-key-cycled --channel {channel}` "
        "(docs/build.md section 12)"
    )


def _non_regular_recovery(channel: str = POWER_CHANNEL) -> str:
    return (
        "then shut the PC down (if powered from the board's 24 V rail), pull the XT90-S key for 5 s, and after reboot "
        "start `tk1-daemon` (`sudo systemctl start tk1-daemon`, which matches `config/robot.yaml`'s `power_source` and "
        "`lower:` body) — or on the Order-1 wall-powered bench PC run "
        f"`sysid.bench power-setup --channel {channel} --source bench` (or `--source pack` on packs; docs/build.md section 12)"
    )


def _symlink_state_refusal(path: Path, *, channel: str = POWER_CHANNEL) -> str:
    return (
        f"pending power-board key-cycle record at {path} is a symlink (not a regular file; refusing to follow "
        f"or overwrite): inspect and remove it manually (`ls -la {path}`), {_non_regular_recovery(channel)}"
    )


def _non_regular_state_refusal(path: Path, *, channel: str = POWER_CHANNEL) -> str:
    return (
        f"pending power-board key-cycle record at {path} is not a regular file (refusing to follow or "
        f"overwrite): inspect and remove it manually (`ls -la {path}`), {_non_regular_recovery(channel)}"
    )


_MAX_STATE_BYTES = 16384


def _inspect_state(path: Path, *, channel: str = POWER_CHANNEL) -> tuple[dict | None, str | None, bool]:
    """Read and validate `path` without following symlinks.

    Returns `(data, error, recoverable_regular_corrupt)`:
    - `(None, None, False)` if absent;
    - `(data, None, False)` if valid JSON matching the key-cycle schema;
    - `(None, reason, True)` if `path` is a regular file whose content/schema is corrupt or malformed (recoverable
      via `--reset-corrupt`);
    - `(None, reason, False)` if `path` is a symlink, non-regular file, or unreadable due to OS/permission errors.
    """
    corrupt_hint = _corrupt_recovery_hint(channel)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return None, None, False
    except OSError as error:
        if error.errno == errno.ELOOP:
            return None, _symlink_state_refusal(path, channel=channel), False
        if error.errno in (errno.EOPNOTSUPP, errno.ENXIO):
            return None, _non_regular_state_refusal(path, channel=channel), False
        try:
            st = os.lstat(path)
        except OSError:
            st = None
        if st is not None:
            if stat.S_ISLNK(st.st_mode):
                return None, _symlink_state_refusal(path, channel=channel), False
            if not stat.S_ISREG(st.st_mode):
                return None, _non_regular_state_refusal(path, channel=channel), False
        return (
            None,
            f"cannot read pending power-board key-cycle record at {path} ({error}): fix ownership/permissions "
            f"(`sudo chown robot:robot {path}` / `sudo chmod 0644 {path}`), then run "
            f"`sysid.bench power-key-cycled --channel {channel}` (docs/build.md section 12)",
            False,
        )
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None, _non_regular_state_refusal(path, channel=channel), False
        chunks: list[bytes] = []
        total = 0
        while total <= _MAX_STATE_BYTES:
            chunk = os.read(fd, _MAX_STATE_BYTES + 1 - total)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        raw_bytes = b"".join(chunks)
    except OSError as error:
        return (
            None,
            f"cannot read pending power-board key-cycle record at {path} ({error}): fix ownership/permissions "
            f"(`sudo chown robot:robot {path}` / `sudo chmod 0644 {path}`), then run "
            f"`sysid.bench power-key-cycled --channel {channel}` (docs/build.md section 12)",
            False,
        )
    finally:
        os.close(fd)
    if len(raw_bytes) > _MAX_STATE_BYTES:
        return (
            None,
            f"pending power-board key-cycle record at {path} exceeds {_MAX_STATE_BYTES} bytes; {corrupt_hint}",
            True,
        )
    try:
        raw = raw_bytes.decode("utf-8", errors="strict")
        data = json.loads(raw, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        return (
            None,
            f"pending power-board key-cycle record at {path} is corrupt ({error}); {corrupt_hint}",
            True,
        )
    if not isinstance(data, dict) or not data or not set(data) <= {"clamp", "trip"}:
        return (
            None,
            f"pending power-board key-cycle record at {path} is invalid; {corrupt_hint}",
            True,
        )
    for key, entry in data.items():
        if not isinstance(entry, dict):
            return (
                None,
                f"pending power-board key-cycle record at {path} has malformed {key!r} entry; {corrupt_hint}",
                True,
            )
        if not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
            return (
                None,
                f"pending power-board key-cycle record at {path} has malformed {key} 'reason'; {corrupt_hint}",
                True,
            )
        wanted_val = entry.get("wanted")
        lo, hi = VOLTS_RANGE if key == "clamp" else OVERCURRENT_RANGE
        unit = "V" if key == "clamp" else "A"
        if not (is_finite_number(wanted_val) and lo <= float(wanted_val) <= hi):
            return (
                None,
                f"pending power-board key-cycle record at {path} has malformed or out-of-range {key} 'wanted' "
                f"({wanted_val!r}; expected {lo:g} to {hi:g} {unit}); {corrupt_hint}",
                True,
            )
        if "stored" in entry and not is_finite_number(entry["stored"]):
            return (
                None,
                f"pending power-board key-cycle record at {path} has malformed {key} 'stored' ({entry.get('stored')!r}); "
                f"{corrupt_hint}",
                True,
            )
        if "boot_id" in entry and not _valid_boot_id(entry["boot_id"]):
            return (
                None,
                f"pending power-board key-cycle record at {path} has malformed {key} 'boot_id' "
                f"({entry.get('boot_id')!r}); {corrupt_hint}",
                True,
            )
    return data, None, False


def _read_state_raw(path: Path, *, channel: str = POWER_CHANNEL) -> tuple[dict | None, str | None]:
    """Read and parse `path` without following symlinks. Returns `(data, None)` if valid, `(None, None)` if absent,
    or `(None, fail_closed_reason)` if corrupt, malformed, non-regular, or unreadable."""
    data, error, _ = _inspect_state(path, channel=channel)
    return data, error


def _write_state(path: Path, data: dict) -> None:
    """Atomically write `data` to `path` with fsync + replace. Fails closed if `path.parent` cannot be written."""
    if not path.parent.is_dir():
        if path == DEFAULT_KEY_CYCLE_STATE:
            raise OSError(
                f"cannot record pending power-board key cycle at {path}: directory {path.parent} does not exist. "
                "Create it with `sudo install -d -o robot -g robot /var/lib/tk1` (docs/software.md)"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".key-cycle-owed.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_boot_id() -> str | None:
    """Return the Linux kernel's per-boot UUID (changes on every host reboot), or None where unavailable."""
    try:
        value = BOOT_ID_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def _valid_boot_id(value: object) -> bool:
    return value is None or (isinstance(value, str) and bool(value.strip()))


class KeyCycleAck(tuple):
    """Result of `acknowledge_key_cycle()`: unpacks as `(clamp_volts, trip_amps, had_record)` and exposes
    `.clamp_volts`, `.trip_amps`, `.had_record`, and `.evidence` (what was actually verified)."""

    evidence: str

    def __new__(cls, clamp_volts: float, trip_amps: float, had_record: bool, evidence: str) -> KeyCycleAck:
        self = super().__new__(cls, (clamp_volts, trip_amps, had_record))
        self.evidence = evidence
        return self

    @property
    def clamp_volts(self) -> float:
        return self[0]

    @property
    def trip_amps(self) -> float:
        return self[1]

    @property
    def had_record(self) -> bool:
        return self[2]

    def __repr__(self) -> str:
        return (
            f"KeyCycleAck(clamp_volts={self[0]!r}, trip_amps={self[1]!r}, "
            f"had_record={self[2]!r}, evidence={self.evidence!r})"
        )


def witness_power_cycle(
    bus: Bus,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    *,
    min_silence: float = KEY_CYCLE_MIN_SILENCE,
    timeout: float = 120.0,
    channel: str = POWER_CHANNEL,
) -> float:
    """Wait for at least `min_silence` seconds of continuous power-board CAN silence followed by a status reply
    from the board coming back online (used on the Order-1 wall-powered bench PC per docs/build.md section 7/C1,
    or when the mini PC is powered ahead of the XT90-S key per section 8, so the host boot ID does not change).
    Returns the witnessed silence duration in seconds, or raises `PowerSetupRefused` on timeout."""
    probe_interval = 0.25
    poll_interval = 0.05
    max_poll_gap = max(2.0 * poll_interval, min(1.0, min_silence / 2.0))
    min_silent_probes = max(2, int(min_silence // (2.0 * probe_interval))) if min_silence >= 2.0 * probe_interval else 1
    try:
        _drain(bus)
    except BusError:
        pass  # interface down / bus-off while board is unpowered is expected silence
    start = now()
    deadline = start + timeout
    prev_t = start
    last_seen = start
    last_query = -math.inf
    pending_probe_at: float | None = None
    silence_since: float | None = None
    last_silent_at: float | None = None
    silent_probes = 0
    while True:
        t = now()
        if t >= deadline:
            raise PowerSetupRefused(
                f"did not witness >= {min_silence:g} s of continuous power-board CAN silence followed by the board "
                f"answering again within {timeout:g} s; pull the XT90-S key for at least {min_silence:g} s and put it "
                f"back while running `sysid.bench power-key-cycled --channel {channel} --wait-cycle`; pending key-cycle "
                "record kept"
            )
        if t - prev_t > max_poll_gap:
            # Process suspended/stalled across a gap too wide to observe CAN continuously; discard in-progress silence
            # and drain stale frames queued during the stall before re-probing.
            silence_since = None
            last_silent_at = None
            silent_probes = 0
            pending_probe_at = None
            last_seen = t
            last_query = -math.inf
            try:
                _drain(bus)
            except BusError:
                pass
        prev_t = t
        saw_status = False
        try:
            frames = bus.receive()
        except BusError:
            frames = []  # transient interface bounce / bus-off while key is pulled is treated as silence
        for frame in frames:
            if parse_status(frame) is not None:
                saw_status = True
        if saw_status:
            if (
                silence_since is not None
                and last_silent_at is not None
                and silent_probes >= min_silent_probes
                and last_silent_at - silence_since >= min_silence
            ):
                return last_silent_at - silence_since
            last_seen = t
            pending_probe_at = None
            silence_since = None
            last_silent_at = None
            silent_probes = 0
        elif pending_probe_at is not None:
            if silence_since is None:
                silence_since = pending_probe_at
            last_silent_at = pending_probe_at
            pending_probe_at = None
            silent_probes += 1
        if (last_query == -math.inf) or (t - last_seen >= probe_interval and t - last_query >= probe_interval):
            last_query = t
            pending_probe_at = t
            try:
                bus.send(query_status())
            except BusError:
                pass  # unacknowledged TX queue while the board is powered off is expected silence
        remaining = deadline - now()
        if remaining <= 0.0:
            continue
        sleep(min(poll_interval, remaining))


def record_key_cycle_owed(
    *,
    clamp: tuple[float | None, float, str] | None = None,
    trip: tuple[float | None, float, str] | None = None,
    state_file: Path | None = None,
    channel: str = POWER_CHANNEL,
) -> None:
    """Persist pending key-cycle obligations (`clamp` and/or `trip`, each `(stored, wanted, reason)`) before sending
    setup frames. `stored` may be `None` when the pre-write readback was non-finite or out of range (omitting
    `"stored"` from the strict RFC-8259 JSON record while preserving `"wanted"` and `"reason"`). Merges with any
    existing valid record so changing one setting never erases the other's pending cycle. Fails closed (raises
    `OSError`) rather than silently clobbering a corrupt, malformed, or non-regular state file. Records the current
    Linux kernel `boot_id` when available and the corresponding `*_NEEDS_KEY_CYCLE` flag is True."""
    if clamp is None and trip is None:
        return
    boot_id = _read_boot_id()
    updates: dict[str, dict[str, float | str]] = {}
    for key, rec, active in (
        ("clamp", clamp, CLAMP_NEEDS_KEY_CYCLE),
        ("trip", trip, TRIP_NEEDS_KEY_CYCLE),
    ):
        if rec is None:
            continue
        stored, wanted, reason = rec
        if (stored is not None and not is_finite_number(stored)) or not is_finite_number(wanted):
            raise ValueError(f"key-cycle {key} values must be finite numbers, got stored={stored!r}, wanted={wanted!r}")
        lo, hi = VOLTS_RANGE if key == "clamp" else OVERCURRENT_RANGE
        if not (lo <= float(wanted) <= hi):
            unit = "V" if key == "clamp" else "A"
            raise ValueError(f"key-cycle {key} wanted must be within {lo:g} to {hi:g} {unit}, got {wanted!r}")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"key-cycle {key} reason must be a non-empty string")
        entry_data: dict[str, float | str] = {"wanted": float(wanted), "reason": reason}
        if stored is not None:
            entry_data["stored"] = float(stored)
        if active and boot_id is not None:
            entry_data["boot_id"] = boot_id
        updates[key] = entry_data
    path = _resolve_state_file(state_file)
    existing, state_error, _ = _inspect_state(path, channel=channel)
    if state_error is not None:
        raise OSError(f"refusing to overwrite unreadable/corrupt key-cycle state: {state_error}")
    merged: dict = dict(existing) if isinstance(existing, dict) else {}
    merged.update(updates)
    _write_state(path, merged)


def load_key_cycle_owed(state_file: Path | None = None, *, channel: str = POWER_CHANNEL) -> str | None:
    """Load any unacknowledged key-cycle obligation from disk (failing closed if the record is corrupt/unreadable).
    Respects `CLAMP_NEEDS_KEY_CYCLE` and `TRIP_NEEDS_KEY_CYCLE` independently."""
    path = _resolve_state_file(state_file)
    data, error, _ = _inspect_state(path, channel=channel)
    if error is not None:
        return error
    if data is None:
        return None
    reasons: list[str] = []
    for key, active in (("clamp", CLAMP_NEEDS_KEY_CYCLE), ("trip", TRIP_NEEDS_KEY_CYCLE)):
        if key not in data or not active:
            continue
        reasons.append(data[key]["reason"])
    return " Also: ".join(reasons) or None


def _read_and_validate_registers(
    bus: Bus, now: Callable[[], float], sleep: Callable[[float], None], *, channel: str = POWER_CHANNEL
) -> tuple[float, float]:
    """Read `0x8003` and `0x8001` from the board and require both to answer with finite, in-range values."""
    stored_clamp = read_discharge_voltage(bus, now, sleep, validate=False)
    stored_trip = read_setting(bus, Param.OVERCURRENT, now, sleep, validate=False)
    if stored_clamp is None or stored_trip is None:
        missing = [name for name, val in (("0x8003", stored_clamp), ("0x8001", stored_trip)) if val is None]
        raise PowerSetupRefused(
            f"no reply from the power board to parameter reads ({', '.join(missing)}); check --channel and that "
            f"the XT90-S key is back in, then run `sysid.bench power-key-cycled --channel {channel}` again"
        )
    if not (is_finite_number(stored_clamp) and VOLTS_RANGE[0] <= float(stored_clamp) <= VOLTS_RANGE[1]):
        raise PowerSetupRefused(
            f"power board full-charge readback ({stored_clamp!r}) is non-finite or outside "
            f"{VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V; pending key-cycle record kept"
        )
    if not (is_finite_number(stored_trip) and OVERCURRENT_RANGE[0] <= float(stored_trip) <= OVERCURRENT_RANGE[1]):
        raise PowerSetupRefused(
            f"power board branch overcurrent readback ({stored_trip!r}) is non-finite or outside "
            f"{OVERCURRENT_RANGE[0]:g} to {OVERCURRENT_RANGE[1]:g} A; pending key-cycle record kept"
        )
    return float(stored_clamp), float(stored_trip)


def _assert_regular_non_symlink(path: Path) -> None:
    try:
        info = os.lstat(path)
    except OSError as error:
        raise PowerSetupRefused(
            f"cannot verify regular file at {path} before recovery ({error}); refusing to modify path"
        ) from None
    if not stat.S_ISREG(info.st_mode):
        raise PowerSetupRefused(
            f"pending power-board key-cycle record at {path} is not a regular file (refusing to follow or modify)"
        )


def stage_corrupt_key_cycle_recovery(
    bus: Bus,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    *,
    state_file: Path | None = None,
    channel: str = POWER_CHANNEL,
) -> tuple[float, float]:
    """Replace a corrupt/malformed regular `key-cycle-owed` file with a clean pending record stamped with the
    current Linux `boot_id` and live finite in-range register readbacks so a 24 V-powered robot (which cannot run
    `--wait-cycle` across a key pull) can recover cleanly via shutdown -> 5 s key pull -> reboot -> `power-key-cycled`.
    Refuses valid records, absent files, symlinks, non-regular files, and unreadable paths."""
    path = _resolve_state_file(state_file)
    _, state_error, recoverable = _inspect_state(path, channel=channel)
    if state_error is None:
        raise PowerSetupRefused(
            f"pending key-cycle record is not corrupt; run `sysid.bench power-key-cycled --channel {channel}` without `--reset-corrupt`"
        )
    if not recoverable:
        raise PowerSetupRefused(f"{state_error}; refusing to reset non-regular or unreadable path")
    clamp_val, trip_val = _read_and_validate_registers(bus, now, sleep, channel=channel)
    boot_id = _read_boot_id()
    staged: dict[str, dict[str, float | str]] = {}
    for key, active, live_val, desc in (
        ("clamp", CLAMP_NEEDS_KEY_CYCLE, clamp_val, f"full-charge setting ({clamp_val:.1f} V)"),
        ("trip", TRIP_NEEDS_KEY_CYCLE, trip_val, f"branch overcurrent trip ({trip_val:g} A)"),
    ):
        if not active:
            continue
        entry: dict[str, float | str] = {
            "stored": live_val,
            "wanted": live_val,
            "reason": (
                f"recovered corrupt key-cycle record for {desc}; a 5 s XT90-S key cycle is still owed: shut the PC "
                f"down and pull the XT90-S key for 5 s, then run `sysid.bench power-key-cycled --channel {channel}` after "
                f"reboot (or start `sysid.bench power-key-cycled --channel {channel} --wait-cycle` and pull the key for 5 s "
                "if the PC stays powered; docs/build.md section 12)"
            ),
        }
        if boot_id is not None:
            entry["boot_id"] = boot_id
        staged[key] = entry
    if not staged:
        raise PowerSetupRefused(
            f"no active *_NEEDS_KEY_CYCLE flag is enabled; run `sysid.bench power-key-cycled --channel {channel} --reset-corrupt` "
            "to clear the corrupt record directly"
        )
    _assert_regular_non_symlink(path)
    _write_state(path, staged)
    return clamp_val, trip_val


def acknowledge_key_cycle(
    bus: Bus,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    *,
    state_file: Path | None = None,
    wait_for_cycle: bool = False,
    reset_corrupt: bool = False,
    min_silence: float = KEY_CYCLE_MIN_SILENCE,
    cycle_timeout: float = 120.0,
    channel: str = POWER_CHANNEL,
) -> KeyCycleAck:
    """Verify both `0x8003` and `0x8001` read back finite, in-range values matching any recorded wanted values,
    verify key-cycle evidence whenever an active `*_NEEDS_KEY_CYCLE` entry recorded a Linux `boot_id` (either the
    host rebooted so `boot_id` changed, or `wait_for_cycle=True` witnessed >= `min_silence` s of continuous board CAN
    silence), and clear the persisted pending key-cycle record. Returns `KeyCycleAck` (unpacking as
    `(clamp_volts, trip_amps, had_record)` with `.evidence`).

    State-file schema is validated BEFORE calling `witness_power_cycle()`, so a corrupt or malformed file never
    wastes a physical 5 s key pull. Pass `reset_corrupt=True` with `wait_for_cycle=True` (or when both
    `*_NEEDS_KEY_CYCLE` flags are False) to clear a corrupt/malformed regular file after witnessing >= `min_silence` s
    of CAN silence and verifying finite in-range register readbacks; `reset_corrupt=True` refuses valid records and
    symlinks/non-regular files."""
    path = _resolve_state_file(state_file)
    had_record = path.exists() or path.is_symlink()
    data, state_error, recoverable = _inspect_state(path, channel=channel)
    if reset_corrupt:
        if state_error is None:
            raise PowerSetupRefused(
                f"pending key-cycle record is not corrupt; run `sysid.bench power-key-cycled --channel {channel}` without `--reset-corrupt`"
            )
        if not recoverable:
            raise PowerSetupRefused(f"{state_error}; refusing to reset non-regular or unreadable path")
        any_active = CLAMP_NEEDS_KEY_CYCLE or TRIP_NEEDS_KEY_CYCLE
        if any_active and not wait_for_cycle:
            raise PowerSetupRefused(
                "cannot clear a corrupt key-cycle record directly without witnessing a 5 s power cycle: pass "
                "`--wait-cycle` (on a wall-powered PC) or call `stage_corrupt_key_cycle_recovery()` / run "
                f"`sysid.bench power-key-cycled --channel {channel} --reset-corrupt` to stage a reboot-verified pending "
                "record first; pending key-cycle record kept"
            )
        if wait_for_cycle:
            witness_power_cycle(bus, now, sleep, min_silence=min_silence, timeout=cycle_timeout, channel=channel)
        clamp_val, trip_val = _read_and_validate_registers(bus, now, sleep, channel=channel)
        _assert_regular_non_symlink(path)
        path.unlink(missing_ok=True)
        evidence = (
            f"corrupt record cleared after >= {min_silence:g} s board silence witnessed"
            if wait_for_cycle
            else "corrupt record cleared; no active key-cycle flag owed"
        )
        return KeyCycleAck(clamp_val, trip_val, True, evidence)
    if state_error is not None:
        raise PowerSetupRefused(f"{state_error}; pending key-cycle record kept")
    if wait_for_cycle:
        witness_power_cycle(bus, now, sleep, min_silence=min_silence, timeout=cycle_timeout, channel=channel)
    clamp_val, trip_val = _read_and_validate_registers(bus, now, sleep, channel=channel)
    active_entries: list[tuple[str, dict]] = []
    if isinstance(data, dict):
        if "clamp" in data and CLAMP_NEEDS_KEY_CYCLE:
            entry = data["clamp"]
            wanted_clamp = float(entry["wanted"])
            if not (abs(clamp_val - wanted_clamp) <= CLAMP_TOLERANCE):
                raise PowerSetupRefused(
                    f"power board full-charge setting reads {clamp_val:.1f} V instead of {wanted_clamp:.1f} V: "
                    "the write did not survive the key cycle (or did not take); pending key-cycle record kept"
                )
            active_entries.append(("clamp", entry))
        if "trip" in data and TRIP_NEEDS_KEY_CYCLE:
            entry = data["trip"]
            wanted_trip = float(entry["wanted"])
            if not (abs(trip_val - wanted_trip) <= CLAMP_TOLERANCE):
                hint = ""
                if (
                    abs(trip_val - OVERCURRENT_RANGE[1]) <= CLAMP_TOLERANCE
                    and abs(wanted_trip - OVERCURRENT_RANGE[1]) > CLAMP_TOLERANCE
                ):
                    hint = (
                        " On a volatile 0x8001 board (reverts to 80 A at power-off), pulling the key resets 0x8001 "
                        "and `power-key-cycled` keeps refusing (and the daemon refuses stand/walk/set_arms) while "
                        "`TRIP_NEEDS_KEY_CYCLE` is `True`: complete C1 Step 4's >10 A branch-load test to prove "
                        "0x8001 acts immediately and set `TRIP_NEEDS_KEY_CYCLE = False` in `lowlevel/powerboard.py`, "
                        f"then run `sysid.bench power-key-cycled --channel {channel}` to clear the record (add "
                        "`--wait-cycle` and pull the key for 5 s on the wall-powered bench PC if "
                        "`CLAMP_NEEDS_KEY_CYCLE` is still `True`, outcome (c)) and "
                        f"`sysid.bench power-setup --channel {channel} --source bench` (or `--source pack` on packs) "
                        "without pulling the key to restore the live trip."
                    )
                raise PowerSetupRefused(
                    f"power board branch overcurrent trip reads {trip_val:g} A instead of {wanted_trip:g} A: "
                    f"the write did not survive the key cycle (or did not take); pending key-cycle record kept.{hint}"
                )
            active_entries.append(("trip", entry))
    if wait_for_cycle:
        evidence = f">= {min_silence:g} s board silence witnessed"
    elif not had_record:
        evidence = ""
    elif not active_entries:
        evidence = "no active key-cycle flag owed"
    else:
        current_boot = _read_boot_id()
        recorded_boots = [entry.get("boot_id") for _, entry in active_entries]
        if current_boot is not None and any(b == current_boot for b in recorded_boots):
            raise PowerSetupRefused(
                "cannot confirm a power cycle: this host has not rebooted since the setting was written "
                "(Linux boot ID unchanged). Shut the PC down, pull the XT90-S key for 5 s, and run "
                f"`sysid.bench power-key-cycled --channel {channel}` after reboot — or, on the Order-1 wall-powered bench "
                "PC (docs/build.md section 7/C1) or if the mini PC is powered ahead of the key (docs/build.md "
                f"section 8), run `sysid.bench power-key-cycled --channel {channel} --wait-cycle` and pull the key for 5 s "
                "while it watches CAN; pending key-cycle record kept"
            )
        if current_boot is None:
            evidence = "operator-confirmed; boot ID unavailable on this OS"
        elif all(isinstance(b, str) and b for b in recorded_boots):
            evidence = "boot ID changed since write"
        else:
            evidence = "operator-confirmed; record had no boot ID"
    path.unlink(missing_ok=True)
    return KeyCycleAck(clamp_val, trip_val, had_record, evidence)


def _snapshot_state(path: Path, *, channel: str = POWER_CHANNEL) -> tuple[bool, dict | None, str | None]:
    exists = path.exists() or path.is_symlink()
    data, err = _read_state_raw(path, channel=channel)
    return exists, data, err


def _restore_state(path: Path, snapshot: tuple[bool, dict | None, str | None]) -> None:
    exists, data, err = snapshot
    if err is not None:
        return  # never clobber an unreadable/corrupt file during rollback
    if not exists:
        path.unlink(missing_ok=True)
    elif data is not None:
        _write_state(path, data)


def _stale_record_reason(
    param: Param,
    existing_data: dict | None,
    stored: float | None,
    wanted: float,
    *,
    channel: str = POWER_CHANNEL,
) -> tuple[float | None, float, str] | None:
    """If `existing_data` already holds a valid pending entry for `param` (while its *_NEEDS_KEY_CYCLE flag is True)
    whose `wanted` differs from the newly written `wanted`, return an updated `(stored, wanted, reason)` so a
    superseded/dropped earlier write (e.g. clamp_test or reverted setting) never wedges `acknowledge_key_cycle()`."""
    key, active = (
        ("clamp", CLAMP_NEEDS_KEY_CYCLE)
        if param is Param.DISCHARGE_VOLTAGE
        else ("trip", TRIP_NEEDS_KEY_CYCLE)
    )
    if not active or not isinstance(existing_data, dict) or key not in existing_data:
        return None
    entry = existing_data[key]
    if not isinstance(entry, dict):
        return None
    prev_wanted = entry.get("wanted")
    if not is_finite_number(prev_wanted):
        return None
    if abs(float(prev_wanted) - wanted) <= CLAMP_TOLERANCE:
        return None
    prev_stored = entry.get("stored")
    ref_stored = (
        float(stored)
        if stored is not None and _is_valid_param_value(param, stored)
        else (float(prev_stored) if is_finite_number(prev_stored) else None)
    )
    if param is Param.DISCHARGE_VOLTAGE:
        reason = (
            f"the power board's full-charge setting was updated to {wanted:.1f} V (regen dump from "
            f"{wanted + DUMP_START:.1f} V, replacing an unacknowledged {float(prev_wanted):.1f} V write). A key cycle "
            "is still owed: shut the PC down and pull the XT90-S key for 5 s, then run "
            f"`sysid.bench power-key-cycled --channel {channel}` after reboot (or on the Order-1 wall-powered bench PC, "
            f"start `sysid.bench power-key-cycled --channel {channel} --wait-cycle` and pull the key for 5 s while it "
            "watches CAN; docs/build.md section 12)"
        )
    else:
        reason = (
            f"the power board's branch overcurrent trip was updated to {wanted:g} A (replacing an unacknowledged "
            f"{float(prev_wanted):g} A write). A key cycle is still owed: shut the PC down and pull the XT90-S key for "
            f"5 s, then run `sysid.bench power-key-cycled --channel {channel}` after reboot (or on the Order-1 wall-powered "
            f"bench PC, start `sysid.bench power-key-cycled --channel {channel} --wait-cycle` and pull the key for 5 s while "
            "it watches CAN; docs/build.md section 12)"
        )
    return (ref_stored, float(wanted), reason)


def merge_key_cycle_owed(first: str | None, second: str | None) -> str | None:
    """Combine two key-cycle obligation strings without duplicating shared clauses."""
    if not first:
        return second or None
    if not second or second in first:
        return first
    if first in second:
        return second
    return f"{first} Also: {second}"


_merge_owed = merge_key_cycle_owed


@dataclass(frozen=True)
class Setup:
    full_charge: float
    """The full-charge value written."""
    stored: float | None
    """What the board held before the write, or None if it did not answer the read."""
    overcurrent: float
    """The branch overcurrent trip written, A."""
    overcurrent_stored: float | None = None
    """The trip the board held before the write, or None if it did not answer the read."""
    input_volts: float | None = None
    """The input the board's status measured before the write, or None without a status."""
    channel: str = POWER_CHANNEL
    """SocketCAN channel used for the power board, threaded into operator hints."""

    @property
    def answered(self) -> bool:
        """The board answered the status and both reads (Neon re-check 2026-12-02, tk1-control-3, base note)."""
        return None not in (self.input_volts, self.stored, self.overcurrent_stored)

    @property
    def clamp_cycle_owed(self) -> str | None:
        """The clamp (0x8003) half of key_cycle_owed, controlled independently by CLAMP_NEEDS_KEY_CYCLE."""
        return key_cycle_owed(self.stored, self.full_charge, channel=self.channel)

    @property
    def trip_cycle_owed(self) -> str | None:
        """The branch overcurrent trip (0x8001) half of key_cycle_owed, controlled by TRIP_NEEDS_KEY_CYCLE."""
        return trip_cycle_owed(self.overcurrent_stored, self.overcurrent, channel=self.channel)

    @property
    def key_cycle_owed(self) -> str | None:
        owed = (self.clamp_cycle_owed, self.trip_cycle_owed)
        return " Also: ".join(reason for reason in owed if reason) or None

    @property
    def lost_readbacks(self) -> tuple[Param, ...]:
        """Key-cycle-sensitive parameters written to a live board without a pre-write `READ_PARAM` reply."""
        if (self.input_volts, self.stored, self.overcurrent_stored) == (None, None, None):
            return ()
        lost: list[Param] = []
        if self.stored is None and CLAMP_NEEDS_KEY_CYCLE:
            lost.append(Param.DISCHARGE_VOLTAGE)
        if self.overcurrent_stored is None and TRIP_NEEDS_KEY_CYCLE:
            lost.append(Param.OVERCURRENT)
        return tuple(sorted(lost))

    @property
    def readback_lost(self) -> str | None:
        """Visible warning when a live board did not answer pre-write read-back before startup writes went out."""
        if not self.lost_readbacks:
            return None
        return _readback_lost_message(self.lost_readbacks, "before startup setup", sticky=False, channel=self.channel)


def configure(
    bus: Bus,
    source: PowerSource,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    *,
    overcurrent: float,
    state_file: Path | None = None,
    channel: str = POWER_CHANNEL,
) -> Setup:
    """Measure the input, read the clamp and the branch overcurrent trip the board holds, write the clamp for
    `source` and `overcurrent` (overcurrent_setting of the body), and return what was held and what was written.

    Reading before writing is what lets the caller say that a key cycle is owed (Fable R3 R3-PW-10). Whenever a
    changed setting's *_NEEDS_KEY_CYCLE flag is True, the obligation is persisted to `state_file` BEFORE `_setup_frames`
    are sent so failed starts, restarts, and bench-CLI writes cannot lose it.
    Raises PowerSetupRefused when `source` does not fit the measurement, after writing the safe setting.
    """
    status = read_status(bus, now, sleep)
    full_charge, refused = discharge_setting(source, None if status is None else status.battery_voltage, channel=channel)
    stored = read_discharge_voltage(bus, now, sleep, validate=False)
    trip = read_setting(bus, Param.OVERCURRENT, now, sleep, validate=False)
    frames = _setup_frames(full_charge, overcurrent)
    setup = Setup(
        full_charge, stored, overcurrent, trip, None if status is None else status.battery_voltage, channel=channel
    )
    path = _resolve_state_file(state_file)
    snap = _snapshot_state(path, channel=channel)
    clamp_rec = (
        (_record_stored(Param.DISCHARGE_VOLTAGE, stored), full_charge, setup.clamp_cycle_owed)
        if setup.clamp_cycle_owed and stored is not None
        else _stale_record_reason(Param.DISCHARGE_VOLTAGE, snap[1], stored, full_charge, channel=channel)
    )
    trip_rec = (
        (_record_stored(Param.OVERCURRENT, trip), overcurrent, setup.trip_cycle_owed)
        if setup.trip_cycle_owed and trip is not None
        else _stale_record_reason(Param.OVERCURRENT, snap[1], trip, overcurrent, channel=channel)
    )
    if clamp_rec is not None or trip_rec is not None:
        record_key_cycle_owed(clamp=clamp_rec, trip=trip_rec, state_file=state_file, channel=channel)
    # Persist before sending any frame so unwritable /var/lib/tk1 fails closed before mutating hardware; roll back a
    # never-sent obligation if bus.send raises BusError before that frame leaves the socket (CARBON-R8-2).
    try:
        bus.send(frames[0])  # DISCHARGE_VOLTAGE
    except BusError:
        if clamp_rec is not None or trip_rec is not None:
            _restore_state(path, snap)
        raise
    try:
        bus.send(frames[1])  # OVERCURRENT
    except BusError as error:
        if trip_rec is not None:
            _restore_state(path, snap)
            if clamp_rec is not None:
                record_key_cycle_owed(clamp=clamp_rec, state_file=state_file, channel=channel)
        lost_clamp = (
            _readback_lost_message((Param.DISCHARGE_VOLTAGE,), "before startup setup", sticky=False, channel=channel)
            if Param.DISCHARGE_VOLTAGE in setup.lost_readbacks
            else None
        )
        raise PowerSetupFailed(str(error), readback_lost=lost_clamp, write_sent=True) from error
    try:
        for frame in frames[2:]:
            bus.send(frame)
    except BusError as error:
        raise PowerSetupFailed(str(error), readback_lost=setup.readback_lost, write_sent=True) from error
    if refused is not None:
        raise PowerSetupRefused(refused, readback_lost=setup.readback_lost)
    return setup


QUERY_EVERY = 1.0
"""Seconds between status queries while the board is silent. A board that restarted may have auto-report off, so
without a query it would never report again."""
assert READ_REPLY_TIMEOUT <= QUERY_EVERY
VERIFY_EVERY = 10.0
"""Seconds between read-only parameter verification probes (`0x8003`, `0x8001`, `0x6004`) while the board is
reporting normally, catching short (< `silence`) restarts where auto-report stayed on or spontaneous reversion."""
BENCH_REGEN_WINDOW = 0.8
"""Seconds of continuous in-range `> BENCH_MAX_INPUT` readings required on `PowerSource.BENCH` to latch a
pack/overtrim refusal (`50.4 V`), of unbroken observed in-range `<= BENCH_MAX_INPUT` readings required on every
pending `PowerSource.BENCH` re-setup before writing `48.0 V` (while the clamp-independent baseline `0x8001` trip,
`0x6004 = 1` RF-off, and `auto_report(True)` go out immediately), and of continuous out-of-range readings required
before a pending `PowerSource.BENCH` re-setup latches a `VOLTS_ORDER` refusal."""
BENCH_CONFIRM_TIMEOUT = 3.0 * BENCH_REGEN_WINDOW
"""Bounded pending-confirmation timeout (seconds of observed status after the first `> BENCH_MAX_INPUT` or
out-of-range reading) on `PowerSource.BENCH`: if periodic `> BENCH_MAX_INPUT` or out-of-range readings prevent
`BENCH_REGEN_WINDOW` of continuous `<= BENCH_MAX_INPUT` across this window (e.g. input hovering near `49.0 V`,
periodic load dips, or repeated corrupt frames), `Monitor` latches the safe pack setting (`50.4 V`) with an
explicit refusal instead of stalling indefinitely."""
BENCH_HIGH_WINDOW = 4.0 * BENCH_REGEN_WINDOW
"""Rolling window (seconds) over which cumulative consecutive `> BENCH_MAX_INPUT` intervals are summed on
`PowerSource.BENCH` so a pack with brief walking dips latches even live without a restart."""
BENCH_HIGH_DUTY_MIN = 2.0 * BENCH_REGEN_WINDOW
"""Minimum cumulative `> BENCH_MAX_INPUT` duration (50 % of `BENCH_HIGH_WINDOW`) required for the rolling
cumulative latch on `PowerSource.BENCH` (cleared whenever the bus settles to `<= BENCH_SETTLED_INPUT`, stays
`<= BENCH_MAX_INPUT` for `BENCH_REGEN_WINDOW / 2`, reports an out-of-range reading, or has a
`> BENCH_REGEN_WINDOW / 2` observation gap)."""
BENCH_SETTLED_INPUT = (FULL_CHARGE[PowerSource.BENCH] + BENCH_MAX_INPUT) / 2.0
"""Midpoint (`48.5 V`) between the nominal `48.0 V` bench supply and `BENCH_MAX_INPUT` (`49.0 V`): a genuine
`48.0 V` supply returns to `<= 48.5 V` between braking bumps and clears cumulative `_high_intervals`, whereas a
12S LiPo pack resting above the `50.0 V` dump-stop dips only into the `48.5..49.0 V` band under walking loads."""


@dataclass(frozen=True)
class Report:
    status: Status
    time: float
    """When it arrived, on the monitor's clock."""
    voltage_untrusted: bool = False
    """True while `status.battery_voltage` cannot be trusted to clear `Supervisor.battery_cut` (an unconfirmed
    out-of-range reading is pending confirmation/recovery, status telemetry has arrived without any non-alias
    in-range reading proving `VOLTS_ORDER` — covering byte-swap aliases, unproven `BENCH` overvoltage excursions
    and dips, post-stall/post-restart sessions, and every session `VOLTS_ORDER` latch — or a `PowerSource.PACK`
    out-of-range refusal is still inside its unbroken valid recovery window)."""


@dataclass
class _PendingRead:
    """In-flight `READ_PARAM` awaiting a reply, tracking its target, send timestamp, and whether the matching
    `WRITE_PARAM` already left the socket so new-silence retries can never lose obligations or readback warnings."""

    wanted: float
    sent_at: float
    written: bool = False


class Monitor:
    """Reads the board's status reports and sets the board up again after it restarts (Fable R2 PWR-05).

    A report that arrives after more than `silence` seconds without one (or without one since start) means the board
    may have restarted and lost the regen clamp, the branch overcurrent trip, the RF remote setting and auto-report:
    the setup frames go out again, with the clamp chosen afresh from the input that report measures. A setup the bus
    refused is owed until one goes out, tried again every QUERY_EVERY seconds: one full transmit queue left a restarted
    board at its 80 A factory trip for good (Neon review 2026-12-02, M9). Once the board has been quiet for `query_after`
    seconds it is queried every QUERY_EVERY seconds: `query_after` is shorter than `silence`, so one lost report is
    asked for before the supervisor's battery rule, which trips at the same `silence`, damps the robot (Fable R4
    R4-SW-10). Two consecutive query-answered reports with no unsolicited auto-report in between prove auto-report
    stopped (such as a short 0.1–2.0 s restart) and trigger a re-setup; periodic read-only checks every `verify_every`
    seconds verify `0x8003`, `0x8001`, and `0x6004` to catch short restarts where auto-report stayed on or spontaneous
    reversion. A gap the PC caused (a stalled daemon) only re-sends the same settings, which is harmless.
    """

    def __init__(
        self,
        bus: Bus,
        source: PowerSource,
        now: Callable[[], float],
        silence: float,
        key_cycle_owed: str | None = None,
        query_after: float | None = None,
        *,
        overcurrent: float,
        answered: bool = True,
        state_file: Path | None = None,
        verify_every: float | None = VERIFY_EVERY,
        lost_readbacks: Iterable[Param] = (),
        channel: str = POWER_CHANNEL,
    ) -> None:
        self.bus, self.source, self._now, self.silence = bus, source, now, silence
        self.channel = channel
        self.overcurrent = overcurrent
        """The branch overcurrent trip written again with the clamp when the board restarts."""
        self._expected_clamp: float = FULL_CHARGE[source]
        """Active full-charge clamp expected on the board during periodic verification probes and live-run
        re-setups, initialized to `FULL_CHARGE[source]` and updated when `_set_up_again()` completes a re-setup."""
        self._source_refused: str | None = None
        """Latched source or byte-order refusal from `discharge_setting()`, preserved across live-run re-setups so a
        latched pack refusal never clears mid-run if the pack sags below `BENCH_MAX_INPUT`."""
        self._recheck_source = False
        """True while a silence / cold-start re-setup is owed so `_set_up_again()` clears any stale latched refusal
        and re-evaluates `discharge_setting()` fresh after a power cycle."""
        self._high_volts_since: float | None = None
        """Timestamp when continuous in-range `battery_voltage > BENCH_MAX_INPUT` observations began on
        `PowerSource.BENCH` (reset on any `<= BENCH_MAX_INPUT` or out-of-range reading, any `> BENCH_REGEN_WINDOW / 2`
        observation gap / silence, or `> silence`)."""
        self._high_volts_min: float | None = None
        """Minimum `battery_voltage` observed during the current `_high_volts_since` episode, used in the latched
        refusal message."""
        self._high_intervals: list[tuple[float, float, float]] = []
        """Observed `(start, end, volts)` high-voltage intervals (`> BENCH_MAX_INPUT`) inside the rolling
        `BENCH_HIGH_WINDOW` window on `PowerSource.BENCH`, cleared on any `<= BENCH_SETTLED_INPUT` reading,
        `BENCH_REGEN_WINDOW / 2` of unbroken `<= BENCH_MAX_INPUT`, an out-of-range reading, or a
        `> BENCH_REGEN_WINDOW / 2` observation gap."""
        self._live_low_since: float | None = None
        """Timestamp when unbroken in-range `<= BENCH_MAX_INPUT` observations began on `PowerSource.BENCH`
        (used to clear `_high_intervals` once the bus stays `<= BENCH_MAX_INPUT` for `BENCH_REGEN_WINDOW / 2`)."""
        self._oor_since: float | None = None
        """Timestamp when continuous out-of-range status observations began on `PowerSource.PACK` or
        `PowerSource.BENCH` (populated live as well as during `_setup_owed`; reset on any in-range reading,
        `> BENCH_REGEN_WINDOW / 2` observation gap / stale contact, or restart)."""
        self._oor_swap_volts: float | None = None
        """First swap-explainable out-of-range voltage observed inside the active continuous `_oor_since` window on
        `PowerSource.PACK` or `PowerSource.BENCH` (populated regardless of `_setup_owed`, cleared whenever
        `_oor_since` is cleared on any in-range frame, `> BENCH_REGEN_WINDOW / 2` gap / stale contact, restart, or
        latch)."""
        self._pack_valid_since: float | None = None
        """Timestamp when unbroken valid in-range status frames began on `PowerSource.PACK` or post-refusal
        `PowerSource.BENCH` while an out-of-range refusal or unconfirmed OOR recovery is active (once
        `BENCH_REGEN_WINDOW` of unbroken in-range telemetry arrives with no new OOR frame, transient OOR clears;
        reset on any OOR frame, `> BENCH_REGEN_WINDOW / 2` gap / stale contact, or restart)."""
        self._oor_latched_volts: float | None = None
        """Above-range swap-explainable (`_volts_order_latch_oor`) out-of-range voltage captured when a proven
        `VOLTS_ORDER` refusal latches on `PACK` or `BENCH` (cleared only on board restart). While set, subsequent
        status frames whose raw bytes alias into `VOLTS_RANGE` (e.g. a flat `38.58 V = 0x0F12` 12S pack reading as
        `46.23 V` in `<H`) cannot set `_ever_saw_in_range_volts` or surface an aliased in-range `battery_voltage` to
        `Supervisor.battery_cut`."""
        self._latched_raw_volts: float | None = None
        """Unmasked in-range voltage from the newest status frame while `_oor_latched_volts` is active, exposed in
        `report()` so `Supervisor.battery_cut_due()` can still cut motor power after 60 s on a flat pack without
        clearing the session latch."""
        self._confirm_low_since: float | None = None
        """Timestamp when unbroken observed in-range `<= BENCH_MAX_INPUT` readings began for the current pending
        `PowerSource.BENCH` re-setup or live OOR recovery (reset on any new silence/queried restart,
        `> BENCH_MAX_INPUT` reading, out-of-range reading, alias-blocked OOR/high-swap recovery, or
        `> BENCH_REGEN_WINDOW / 2` gap)."""
        self._confirm_elapsed = 0.0
        """Cumulative observed status time (`<= BENCH_REGEN_WINDOW / 2` gaps only) elapsed during the current
        `PowerSource.BENCH` confirmation or live/post-restart OOR / high-swap-alias episode."""
        self._confirm_peak_high: float | None = None
        """Highest in-range `> BENCH_MAX_INPUT` voltage observed during the current pending `PowerSource.BENCH`
        confirmation episode (arms the `BENCH_CONFIRM_TIMEOUT` hover fallback)."""
        self._confirm_high_alias_volts: float | None = None
        """In-range `<= BENCH_MAX_INPUT` reading on unproven `PowerSource.BENCH` whose byte-swapped value lies in
        `(BENCH_MAX_INPUT, VOLTS_RANGE[1]]` (e.g. `46.28 V <-> 51.38 V` 12S pack), blocking the `48.0 V` bench clamp
        and arming the `BENCH_CONFIRM_TIMEOUT` refusal fallback until a non-alias reading proves `VOLTS_ORDER`."""
        self._confirm_oor_volts: float | None = None
        """Out-of-range voltage observed during the current confirmation or live OOR episode (holds
        `voltage_untrusted=True` until `BENCH_REGEN_WINDOW` of unbroken in-range telemetry arrives, and arms the
        `BENCH_CONFIRM_TIMEOUT` hover fallback if intermittent OOR frames prevent recovery)."""
        self._ever_saw_in_range_volts = bool(VOLTS_ORDER_VERIFIED)
        """True when `VOLTS_ORDER_VERIFIED` is True or once a non-alias in-range status frame
        (`VOLTS_RANGE[0] <= v <= VOLTS_RANGE[1]` and `not _is_volts_order_alias(v)`) has been confirmed since start
        (or since the last `> silence` / queried restart), proving `VOLTS_ORDER` matches the answering board. Never
        poisoned by 12S or sub-15 V byte-swap aliasing bands and never cleared by the `BENCH_REGEN_WINDOW` settle."""
        self._baseline_sent = False
        """True once the clamp-independent safety baseline (`0x8001` trip, `0x6004 = 1` RF-off, `auto_report(True)`)
        has been sent for the current pending `PowerSource.BENCH` re-setup while `0x8003` awaits confirmation."""
        self._last_baseline = -math.inf
        self._awaiting_confirm_query = False
        """True when a confirmation `query_status()` is in flight."""
        self._need_fresh_status = False
        """True when a live verify mismatch arrived without a status frame in the same tick on `PowerSource.BENCH`,
        staying True until a fresh status frame arrives (or re-setup finishes)."""
        self._fresh_status_since: float | None = None
        """Timestamp when `_need_fresh_status` was armed so fast `BENCH_REGEN_WINDOW / 5` retries stay bounded within
        `BENCH_REGEN_WINDOW / 2` before backing off to `QUERY_EVERY` on a dead bus."""
        self.query_after = silence if query_after is None else query_after
        self.verify_every = verify_every
        self._state_file = state_file
        self.key_cycle_owed = _merge_owed(load_key_cycle_owed(state_file, channel=channel), key_cycle_owed)
        """Set when the clamp or branch overcurrent trip the board held differed from the one written (while its
        *_NEEDS_KEY_CYCLE flag is True), loaded from the persisted record at start (from `configure` or bench writes)
        or set after a restart: the old setting may act until the key is pulled and acknowledged."""
        self._reads: dict[Param, deque[_PendingRead]] = {}
        """Per-parameter FIFO queues of in-flight `READ_PARAM` entries awaiting the board's pre-write replies."""
        self._verify_reads: dict[Param, tuple[float | int, float]] = {}
        """Per-parameter in-flight read-only verification probes `(expected_value, sent_at)`."""
        self._verify_stored: dict[Param, float] = {}
        """Per-parameter pre-write readback cached on a mismatching periodic verify read for `Param.DISCHARGE_VOLTAGE`
        or `Param.OVERCURRENT`, persisted only once a subsequent `WRITE_PARAM` actually leaves `bus.send()`."""
        self._startup_lost_readbacks: set[Param] = set(lost_readbacks)
        self._resetup_lost_readbacks: set[Param] = set()
        self._lost_readbacks: set[Param] = set(self._startup_lost_readbacks)
        self.readback_lost: str | None = None
        """Visible warning set if startup or re-setup `READ_PARAM` replies time out (obligation unknown)."""
        if self._lost_readbacks:
            self._refresh_readback_lost()
        self._setup_owed = False
        """A re-setup has been requested and has not gone out yet."""
        self._restart_detected = False
        """True while a pending re-setup was triggered by a detected board restart or register reversion (silence,
        two consecutive queried replies with auto-report off, or a periodic verify mismatch), rather than solely by
        a mid-run bench-overvoltage latch."""
        self._last_setup = -math.inf
        self._last_verify = now()
        self._awaiting_query_reply = False
        self._queried_replies = 0
        self.latest: Report | None = None
        self.restarts = 0
        """Times the setup frames were sent again after a detected board restart or register reversion (silence,
        two consecutive queried replies, or a periodic verify mismatch); excludes mid-run bench-overvoltage latches."""
        self.resetups = 0
        """Total times the setup frames were sent again (restarts plus mid-run bench-overvoltage latches)."""
        self._setup_send_error: str | None = None
        self._confirm_error: str | None = None
        self._persist_error: str | None = None
        self.setup_error: str | None = None
        """Why the last re-setup did not go as configured: a bus that refused it, a bench setting refused for the
        measured input (the pack setting was written instead), or a sticky persist error from `_read_reply()`."""
        self._contact = now() if answered else -math.inf
        """The last report, or start: configure() has just talked to the board. If it did not answer configure's
        reads, its first report owes the setup and the read-back, as after a silence: a board that came up within
        `silence` kept the trip it held, unread (Neon re-check 2026-12-02, tk1-control-3, base note)."""
        self._last_reply = -math.inf
        """Timestamp of the most recent decoded `READ_PARAM` / periodic-verify reply from the board, bounding
        `_set_up_again()` retries so blind writes never fire into a silent or browned-out board."""
        self._last_query = -math.inf

    def _refresh_readback_lost(self) -> None:
        if self._startup_lost_readbacks and self._resetup_lost_readbacks:
            when = f"before startup setup and within {READ_REPLY_TIMEOUT:g} s after re-setup"
        elif self._resetup_lost_readbacks:
            when = f"within {READ_REPLY_TIMEOUT:g} s after re-setup"
        else:
            when = "before startup setup"
        self.readback_lost = _readback_lost_message(self._lost_readbacks, when, channel=self.channel)

    def _expire_reads(self, now: float) -> None:
        for param, (_, sent_at) in list(self._verify_reads.items()):
            if now - sent_at >= READ_REPLY_TIMEOUT:
                del self._verify_reads[param]
        lost: list[Param] = []
        for param, queue in list(self._reads.items()):
            while queue and now - queue[0].sent_at >= READ_REPLY_TIMEOUT:
                read = queue.popleft()
                if read.written and (
                    CLAMP_NEEDS_KEY_CYCLE if param is Param.DISCHARGE_VOLTAGE else TRIP_NEEDS_KEY_CYCLE
                ):
                    lost.append(param)
            if not queue:
                del self._reads[param]
        if lost:
            self._resetup_lost_readbacks.update(lost)
            self._lost_readbacks.update(lost)
            self._refresh_readback_lost()

    def setup_pending(self) -> str | None:
        """Non-null while re-setup frames have not gone out yet or re-setup read-back replies are still in flight.

        Read-only: read-back expiry runs solely inside `poll()` after draining the CAN bus so a `board_block()` /
        `report()` call during a control-loop stall can never expire an already-queued board reply before `poll()`
        receives it."""
        if self._setup_owed:
            return self.setup_error or "power board setup is pending after silence; waiting to send configuration"
        if self._reads:
            awaiting = [
                param
                for param, queue in self._reads.items()
                if any(read.written for read in queue)
                and (CLAMP_NEEDS_KEY_CYCLE if param is Param.DISCHARGE_VOLTAGE else TRIP_NEEDS_KEY_CYCLE)
            ]
            if awaiting:
                codes = ", ".join(f"0x{int(param):04x}" for param in awaiting)
                return f"waiting for power board setting read-back ({codes}) after re-setup; call stand again"
        return None

    @property
    def voltage_untrusted(self) -> bool:
        """True while status voltage readings cannot be trusted to clear `Supervisor.battery_cut`: an unconfirmed
        out-of-range reading is pending confirmation/recovery (covering live `PACK` OOR, post-refusal `BENCH` OOR,
        and non-latched `PACK` OOR refusals), or status telemetry has arrived without any non-alias in-range reading
        proving `VOLTS_ORDER` (covering byte-swap aliases, unproven `BENCH` overvoltage excursions and dips,
        post-stall/post-restart sessions, and every session `VOLTS_ORDER` latch)."""
        return (
            self._confirm_oor_volts is not None
            or (not self._ever_saw_in_range_volts and self.latest is not None)
        )

    def report(self) -> dict:
        """Status dictionary matching `Hardware.board_report()`."""
        pending = self.setup_pending()
        data: dict[str, object] = {
            "faults": [] if self.latest is None else list(self.latest.status.faults),
            "restarts": self.restarts,
            "setup_error": self.setup_error or pending,
            "key_cycle_owed": self.key_cycle_owed,
        }
        if self.resetups != self.restarts:
            data["resetups"] = self.resetups
        if self.readback_lost is not None:
            data["readback_lost"] = self.readback_lost
        if self.voltage_untrusted:
            data["voltage_untrusted"] = True
            if self._confirm_oor_volts is not None:
                data["voltage_untrusted_reason"] = (
                    f"recent out-of-range power-board voltage reading is still confirming recovery "
                    f"({BENCH_REGEN_WINDOW:g} s of unbroken in-range telemetry required)"
                )
            if not self._ever_saw_in_range_volts:
                data["volts_order_unproven"] = True
        if self._oor_latched_volts is not None:
            data["telemetry_latched"] = True
            if self._latched_raw_volts is not None:
                data["latched_raw_volts"] = self._latched_raw_volts
        return data

    def _send_verify_reads(self, now: float) -> None:
        self._last_verify = now
        checks: tuple[tuple[Param, float | int], ...] = (
            (Param.DISCHARGE_VOLTAGE, self._expected_clamp),
            (Param.OVERCURRENT, self.overcurrent),
            (Param.REMOTE_CONTROL, 1),
        )
        for param, expected in checks:
            try:
                self.bus.send(read_param(param))
            except BusError:
                return
            self._verify_reads[param] = (expected, now)

    def _refresh_setup_error(self) -> None:
        self.setup_error = _merge_owed(
            _merge_owed(self._setup_send_error, self._confirm_error), self._persist_error
        )

    def _clear_bench_confirm_state(self) -> None:
        self._confirm_low_since = None
        self._confirm_elapsed = 0.0
        self._confirm_peak_high = None
        self._confirm_high_alias_volts = None
        self._confirm_oor_volts = None

    def _reset_for_board_restart(self, *, clear_verify_reads: bool) -> None:
        """Reset per-session voltage, refusal, and cached verify state when a board restart is detected
        (either `gap > self.silence` or `_queried_replies >= 2`).

        `clear_verify_reads` is False on `_queried_replies >= 2` because a `< READ_REPLY_TIMEOUT` periodic
        verify read may still be in flight on the CAN wire and must continue blocking `_set_up_again()` via
        `verify_blocks_setup` until its reply arrives or expires."""
        self._setup_owed = True
        self._restart_detected = True
        self._recheck_source = True
        self._source_refused = None
        self._expected_clamp = FULL_CHARGE[self.source]
        self._setup_send_error = None
        self._confirm_error = None
        self._refresh_setup_error()
        self._high_volts_since = None
        self._high_volts_min = None
        self._high_intervals.clear()
        self._live_low_since = None
        self._oor_since = None
        self._oor_swap_volts = None
        self._pack_valid_since = None
        self._oor_latched_volts = None
        self._latched_raw_volts = None
        self._clear_bench_confirm_state()
        self._ever_saw_in_range_volts = bool(VOLTS_ORDER_VERIFIED)
        if clear_verify_reads:
            self._verify_reads.clear()
        self._verify_stored.clear()
        self._baseline_sent = False
        self._queried_replies = 0
        self._awaiting_query_reply = False
        self._awaiting_confirm_query = False

    def _high_volts_total(self, now: float) -> float:
        cutoff = now - BENCH_HIGH_WINDOW
        total = 0.0
        for start, end, _ in self._high_intervals:
            if end <= cutoff:
                continue
            total += end - max(start, cutoff)
        return total

    def _sustained_bench_overvoltage(self, now: float) -> bool:
        """True when `PowerSource.BENCH` has observed continuous in-range `> BENCH_MAX_INPUT` across
        `BENCH_REGEN_WINDOW`, or cumulative `> BENCH_MAX_INPUT` totaling `BENCH_HIGH_DUTY_MIN` within
        `BENCH_HIGH_WINDOW` without settling to `<= BENCH_SETTLED_INPUT` or staying `<= BENCH_MAX_INPUT`
        for `BENCH_REGEN_WINDOW / 2`."""
        assert self.source is PowerSource.BENCH
        if self._high_volts_since is not None and now - self._high_volts_since >= BENCH_REGEN_WINDOW - 1e-9:
            return True
        return self._high_volts_total(now) >= BENCH_HIGH_DUTY_MIN - 1e-9

    def _confirm_hover_timed_out(self, now: float) -> bool:
        """True when `PowerSource.BENCH` saw an out-of-range reading (live or pending re-setup), `> BENCH_MAX_INPUT`
        during pending re-setup, or an unproven high-swap alias and still failed to complete `BENCH_REGEN_WINDOW` of
        continuous valid `<= BENCH_MAX_INPUT` across `BENCH_CONFIRM_TIMEOUT` of observed status."""
        assert self.source is PowerSource.BENCH and self._source_refused is None
        if (
            self._confirm_oor_volts is None
            and self._confirm_peak_high is None
            and self._confirm_high_alias_volts is None
        ):
            return False
        return self._confirm_elapsed >= BENCH_CONFIRM_TIMEOUT - 1e-9

    def _awaiting_bench_confirm(self, now: float | None = None) -> bool:
        """True while a pending `PowerSource.BENCH` re-setup cannot yet write `0x8003 = 48.0 V`:
        requires unbroken observed fresh in-range `<= BENCH_MAX_INPUT` status frames across
        `BENCH_REGEN_WINDOW` (`_confirm_low_since` is cleared on stale contact, `> BENCH_REGEN_WINDOW / 2` gap,
        out-of-range frames, `> BENCH_MAX_INPUT`, unproven high-swap aliases, `BusError` retry, or new
        silence/queried restart; sustained `>= BENCH_REGEN_WINDOW` overvoltage or out-of-range readings latch
        `_source_refused` and release `_set_up_again()`)."""
        if self.source is not PowerSource.BENCH or self._source_refused is not None:
            return False
        assert self.latest is not None
        if (
            self._need_fresh_status
            or self._confirm_low_since is None
            or self._contact - self._confirm_low_since < BENCH_REGEN_WINDOW - 1e-9
        ):
            return True
        return now is not None and now > self._contact

    def _merge_refusal_send_error(self, prev_refused: str | None, refused: str) -> None:
        send_error = self._setup_send_error
        if send_error != prev_refused:
            assert send_error is not None
            tail = send_error.removeprefix(f"{prev_refused} Also: ") if prev_refused is not None else send_error
            self._setup_send_error = _merge_owed(refused, tail)
        else:
            self._setup_send_error = refused

    def _latch_volts_order_oor(self, oor_volts: float, full_charge: float, refused: str) -> None:
        """Permanently latch a proven `VOLTS_ORDER` fault for the current board session (on `PowerSource.PACK` or
        upgrading an existing non-`VOLTS_ORDER` `PowerSource.BENCH` refusal) so subsequent byte-swap alias frames
        cannot clear it or `Supervisor.battery_cut`."""
        self._oor_latched_volts = oor_volts
        self._expected_clamp = full_charge
        prev_refused = self._source_refused
        self._source_refused = refused
        self._recheck_source = False
        self._oor_since = None
        self._oor_swap_volts = None
        self._pack_valid_since = None
        self._clear_bench_confirm_state()
        self._merge_refusal_send_error(prev_refused, refused)
        self._confirm_error = None
        self._refresh_setup_error()

    def _latch_bench_refusal(
        self, full_charge: float, refused: str, *, oor_volts: float | None = None
    ) -> None:
        self._expected_clamp = full_charge
        self._source_refused = refused
        self._recheck_source = False
        if oor_volts is not None and not self._ever_saw_in_range_volts and _volts_order_latch_oor(oor_volts):
            self._oor_latched_volts = oor_volts
        self._oor_since = None
        self._oor_swap_volts = None
        self._confirm_low_since = None
        self._confirm_elapsed = 0.0
        self._confirm_peak_high = None
        self._confirm_high_alias_volts = None
        if oor_volts is None or self._oor_latched_volts is not None:
            self._confirm_oor_volts = None
        self._need_fresh_status = False
        self._fresh_status_since = None
        self._merge_refusal_send_error(None, refused)
        self._confirm_error = None
        self._refresh_setup_error()
        self._setup_owed = True

    def _latch_sustained_bench_overvoltage(self, now: float) -> None:
        assert self._high_volts_since is not None
        if (
            self._confirm_oor_volts is not None
            and not self._ever_saw_in_range_volts
            and _volts_order_latch_oor(self._confirm_oor_volts)
        ):
            high_v = (
                self._high_volts_min
                if now - self._high_volts_since >= BENCH_REGEN_WINDOW - 1e-9
                else min(volts for _, end, volts in self._high_intervals if end > now - BENCH_HIGH_WINDOW)
            )
            assert high_v is not None
            full_charge = FULL_CHARGE[PowerSource.PACK]
            hint = _power_raw_hint(self.channel)
            refused = (
                f"power_source is bench, and the input both read {self._confirm_oor_volts:.1f} V "
                f"(outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V) and stayed above {BENCH_MAX_INPUT:.1f} V "
                f"(at least {high_v:.1f} V): the status frame's voltages are probably not in the byte order "
                f"lowlevel.powerboard.VOLTS_ORDER names ({VOLTS_ORDER!r}). Using the pack setting ({full_charge:.1f} V); "
                f"read the first two data bytes of a status frame from `{hint}` and set VOLTS_ORDER (docs/build.md, C2)"
            )
            self._latch_bench_refusal(full_charge, refused, oor_volts=self._confirm_oor_volts)
            return
        if now - self._high_volts_since >= BENCH_REGEN_WINDOW - 1e-9:
            assert self._high_volts_min is not None
            full_charge, refused = discharge_setting(self.source, self._high_volts_min, channel=self.channel)
            assert refused is not None
        else:
            cutoff = now - BENCH_HIGH_WINDOW
            sample_volts = min(volts for _, end, volts in self._high_intervals if end > cutoff)
            total = self._high_volts_total(now)
            full_charge = FULL_CHARGE[PowerSource.PACK]
            refused = (
                f"power_source is bench, but the input stayed above {BENCH_MAX_INPUT:.1f} V for "
                f"{total:.1f} s of the last {BENCH_HIGH_WINDOW:g} s (at least {sample_volts:.1f} V) "
                f"without settling to 48.0 V: using the pack setting ({full_charge:.1f} V). "
                "Pull the packs and leave the supply at 48.0 V, or set power_source: pack"
            )
        self._latch_bench_refusal(full_charge, refused)

    def _record_confirm_oor(self, volts: float) -> None:
        """Record an out-of-range reading without letting a non-latching OOR reading (e.g. `0.0 V`, `0xFFFF`,
        or a sub-15 V brownout) mask a later above-range swap-explainable `VOLTS_ORDER` reading."""
        if self._confirm_oor_volts is None or (
            not _volts_order_latch_oor(self._confirm_oor_volts) and _volts_order_latch_oor(volts)
        ):
            self._confirm_oor_volts = volts

    def _sustained_oor_volts(self, current_volts: float) -> float:
        """Prefer an above-range swap-explainable OOR reading captured earlier in the active continuous `_oor_since`
        window so a trailing byte-symmetric or sub-15 V frame cannot mask a wrong-`VOLTS_ORDER` continuous episode,
        without leaking pre-gap frames across `> BENCH_REGEN_WINDOW / 2` gaps."""
        if (
            not self._ever_saw_in_range_volts
            and not _volts_order_latch_oor(current_volts)
            and self._oor_swap_volts is not None
        ):
            return self._oor_swap_volts
        return current_volts

    def _oor_refusal(self, oor_volts: float, *, sustained: bool = False) -> tuple[float, str | None]:
        """Refuse an out-of-range voltage reading, blaming `VOLTS_ORDER` only when no valid in-range frame has
        proven byte order right and `oor_volts` is above `VOLTS_RANGE[1]` with its swap inside `VOLTS_RANGE`."""
        if not self._ever_saw_in_range_volts and _volts_order_latch_oor(oor_volts):
            return discharge_setting(self.source, oor_volts, channel=self.channel)
        full_charge = FULL_CHARGE[PowerSource.PACK]
        hint = _power_raw_hint(self.channel)
        if sustained:
            return full_charge, (
                f"power_source is {self.source.value}, but the input continuously read {oor_volts:.1f} V "
                f"(outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V) for {BENCH_REGEN_WINDOW:g} s: "
                f"using the pack setting ({full_charge:.1f} V). Check the power-board CAN link, 120 ohm "
                f"termination, and power-board telemetry (`{hint}`)"
            )
        return full_charge, (
            f"the input reads {oor_volts:.1f} V (outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V): "
            f"using the pack setting ({full_charge:.1f} V). Check the power-board CAN link, 120 ohm "
            f"termination, and power-board telemetry (`{hint}`)"
        )

    def _latch_bench_hover_timeout(self) -> None:
        full_charge = FULL_CHARGE[PowerSource.PACK]
        hint = _power_raw_hint(self.channel)
        if self._confirm_peak_high is not None and self._confirm_oor_volts is not None:
            if not self._ever_saw_in_range_volts and _volts_order_latch_oor(self._confirm_oor_volts):
                refused = (
                    f"power_source is bench, but the input both exceeded {BENCH_MAX_INPUT:.1f} V "
                    f"(up to {self._confirm_peak_high:.1f} V) and read {self._confirm_oor_volts:.1f} V "
                    f"(outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V) without staying in range at or below "
                    f"{BENCH_MAX_INPUT:.1f} V for {BENCH_REGEN_WINDOW:g} s within {BENCH_CONFIRM_TIMEOUT:g} s: "
                    f"the status frame's voltages are probably not in the byte order lowlevel.powerboard.VOLTS_ORDER "
                    f"names ({VOLTS_ORDER!r}). Using the pack setting ({full_charge:.1f} V); read the first two data "
                    f"bytes of a status frame from `{hint}` and set VOLTS_ORDER (docs/build.md, C2)"
                )
            else:
                refused = (
                    f"power_source is bench, but the input both exceeded {BENCH_MAX_INPUT:.1f} V "
                    f"(up to {self._confirm_peak_high:.1f} V) and read {self._confirm_oor_volts:.1f} V "
                    f"(outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V) without staying in range at or below "
                    f"{BENCH_MAX_INPUT:.1f} V for {BENCH_REGEN_WINDOW:g} s within {BENCH_CONFIRM_TIMEOUT:g} s: "
                    f"using the pack setting ({full_charge:.1f} V). Check both the supply/packs (pull any packs and "
                    "leave the supply at 48.0 V) and the power-board CAN link, 120 ohm termination, and telemetry "
                    f"(`{hint}`)"
                )
            self._latch_bench_refusal(full_charge, refused, oor_volts=self._confirm_oor_volts)
            return
        if self._confirm_peak_high is not None:
            refused = (
                f"power_source is bench, but the input repeatedly exceeded {BENCH_MAX_INPUT:.1f} V "
                f"(up to {self._confirm_peak_high:.1f} V) and did not settle at or below {BENCH_MAX_INPUT:.1f} V "
                f"within {BENCH_CONFIRM_TIMEOUT:g} s: using the pack setting ({full_charge:.1f} V). "
                "Pull the packs and leave the supply at 48.0 V, or set power_source: pack"
            )
            self._latch_bench_refusal(full_charge, refused)
            return
        if self._confirm_oor_volts is not None:
            if not self._ever_saw_in_range_volts and _volts_order_latch_oor(self._confirm_oor_volts):
                full_charge, refused = discharge_setting(self.source, self._confirm_oor_volts, channel=self.channel)
                assert refused is not None
                self._latch_bench_refusal(full_charge, refused, oor_volts=self._confirm_oor_volts)
                return
            if self._ever_saw_in_range_volts:
                refused = (
                    f"power_source is bench, but the input intermittently read {self._confirm_oor_volts:.1f} V "
                    f"(outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V) among in-range readings and did not stay in range "
                    f"at or below {BENCH_MAX_INPUT:.1f} V for {BENCH_REGEN_WINDOW:g} s within {BENCH_CONFIRM_TIMEOUT:g} s: "
                    f"using the pack setting ({full_charge:.1f} V). Check the power-board CAN link, 120 ohm termination, "
                    f"and power-board telemetry (`{hint}`)"
                )
            else:
                refused = (
                    f"power_source is bench, but the input read {self._confirm_oor_volts:.1f} V "
                    f"(outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V) and did not report valid in-range telemetry "
                    f"at or below {BENCH_MAX_INPUT:.1f} V for {BENCH_REGEN_WINDOW:g} s within {BENCH_CONFIRM_TIMEOUT:g} s: "
                    f"using the pack setting ({full_charge:.1f} V). Check the power-board CAN link, 120 ohm termination, "
                    f"and power-board telemetry (`{hint}`)"
                )
            self._latch_bench_refusal(full_charge, refused, oor_volts=self._confirm_oor_volts)
            return
        assert self._confirm_high_alias_volts is not None
        full_charge, refused = _bench_high_alias_refusal(self._confirm_high_alias_volts, self.channel)
        self._latch_bench_refusal(full_charge, refused)

    def now(self) -> float:
        """Current time on the monitor's clock."""
        return self._now()

    def poll(self) -> Report | None:
        now = self._now()
        for frame in self.bus.receive():
            status = parse_status(frame)
            if status is None:
                self._read_reply(frame, now)
                continue
            self._need_fresh_status = False
            self._fresh_status_since = None
            prev_contact = self._contact
            gap = now - prev_contact
            if gap > self.silence:
                self._reset_for_board_restart(clear_verify_reads=True)
            elif self._awaiting_query_reply:
                self._awaiting_query_reply = False
                self._queried_replies += 1
                if self._queried_replies >= 2:
                    self._reset_for_board_restart(clear_verify_reads=False)
            elif self._awaiting_confirm_query:
                self._awaiting_confirm_query = False
            else:
                self._queried_replies = 0
            if gap > BENCH_REGEN_WINDOW / 2.0 + 1e-9:
                self._confirm_low_since = None
                self._baseline_sent = False
                self._live_low_since = None
                self._oor_since = None
                self._oor_swap_volts = None
                self._pack_valid_since = None
                self._high_volts_since = None
                self._high_volts_min = None
                self._high_intervals.clear()
            prev_was_high = self._high_volts_since is not None
            if 0.0 < gap <= BENCH_REGEN_WINDOW / 2.0 + 1e-9 and (
                self._confirm_oor_volts is not None
                or self._confirm_peak_high is not None
                or self._confirm_high_alias_volts is not None
            ):
                self._confirm_elapsed += gap
            if VOLTS_RANGE[0] <= status.battery_voltage <= VOLTS_RANGE[1]:
                if self._oor_latched_volts is None:
                    # Only update in-range tracking when no session VOLTS_ORDER latch is active; when latched, the
                    # single rewrite below pins status.battery_voltage to _oor_latched_volts.
                    self._oor_since = None
                    self._oor_swap_volts = None
                    is_alias = _is_volts_order_alias(status.battery_voltage)
                    if not is_alias:
                        self._ever_saw_in_range_volts = True
                        if self._confirm_high_alias_volts is not None:
                            self._confirm_high_alias_volts = None
                            if self._confirm_oor_volts is None and self._confirm_peak_high is None:
                                self._confirm_elapsed = 0.0
                    elif (
                        self.source is PowerSource.BENCH
                        and self._source_refused is None
                        and not self._ever_saw_in_range_volts
                        and _is_bench_high_swap_alias(status.battery_voltage)
                    ):
                        self._confirm_high_alias_volts = status.battery_voltage
                    alias_blocks_oor = (
                        not self._ever_saw_in_range_volts
                        and self._confirm_oor_volts is not None
                        and _volts_order_latch_oor(self._confirm_oor_volts)
                    )
                    oor_recovering_in_range = (
                        self._confirm_oor_volts is not None
                        and not alias_blocks_oor
                        and (
                            self.source is PowerSource.PACK
                            or self._source_refused is not None
                            or (not self._setup_owed and self._confirm_high_alias_volts is None)
                        )
                    )
                    if oor_recovering_in_range:
                        if self._pack_valid_since is None:
                            self._pack_valid_since = now
                        elif now - self._pack_valid_since >= BENCH_REGEN_WINDOW - 1e-9:
                            self._clear_bench_confirm_state()
                            self._pack_valid_since = None
                            if self.source is PowerSource.PACK and self._source_refused is not None:
                                prev_refused = self._source_refused
                                if self._setup_send_error == prev_refused:
                                    self._setup_send_error = None
                                elif self._setup_send_error is not None:
                                    self._setup_send_error = self._setup_send_error.removeprefix(
                                        f"{prev_refused} Also: "
                                    )
                                self._source_refused = None
                            self._confirm_error = None
                            self._refresh_setup_error()
                    else:
                        self._pack_valid_since = None
                    if self.source is PowerSource.BENCH and status.battery_voltage > BENCH_MAX_INPUT:
                        self._confirm_low_since = None
                        self._live_low_since = None
                        if self._setup_owed and self._source_refused is None:
                            self._confirm_peak_high = (
                                status.battery_voltage
                                if self._confirm_peak_high is None
                                else max(self._confirm_peak_high, status.battery_voltage)
                            )
                        if prev_was_high and 0.0 < gap <= BENCH_REGEN_WINDOW / 2.0 + 1e-9:
                            cutoff = now - BENCH_HIGH_WINDOW - 1e-9
                            self._high_intervals = [iv for iv in self._high_intervals if iv[1] > cutoff]
                            self._high_intervals.append((prev_contact, now, status.battery_voltage))
                        if self._high_volts_since is None:
                            self._high_volts_since = now
                            self._high_volts_min = status.battery_voltage
                        else:
                            assert self._high_volts_min is not None
                            self._high_volts_min = min(self._high_volts_min, status.battery_voltage)
                    else:
                        self._high_volts_since = None
                        self._high_volts_min = None
                        if self.source is PowerSource.BENCH:
                            if status.battery_voltage <= BENCH_SETTLED_INPUT:
                                self._high_intervals.clear()
                            if self._live_low_since is None:
                                self._live_low_since = now
                            elif now - self._live_low_since >= BENCH_REGEN_WINDOW / 2.0 - 1e-9:
                                self._high_intervals.clear()
                            if self._setup_owed and self._source_refused is None:
                                if alias_blocks_oor or self._confirm_high_alias_volts is not None:
                                    self._confirm_low_since = None
                                else:
                                    if self._confirm_low_since is None:
                                        self._confirm_low_since = now
                                    elif now - self._confirm_low_since >= BENCH_REGEN_WINDOW - 1e-9:
                                        self._confirm_elapsed = 0.0
                                        self._confirm_peak_high = None
                                        self._confirm_oor_volts = None
            else:
                self._high_volts_since = None
                self._high_volts_min = None
                self._high_intervals.clear()
                self._live_low_since = None
                self._confirm_low_since = None
                self._pack_valid_since = None
                if self._oor_latched_volts is None:
                    self._record_confirm_oor(status.battery_voltage)
                track_volts_order_oor = (
                    not self._ever_saw_in_range_volts
                    and self._oor_latched_volts is None
                    and _volts_order_latch_oor(status.battery_voltage)
                )
                if (self.source is PowerSource.BENCH and self._source_refused is None) or track_volts_order_oor:
                    if self._oor_since is None:
                        self._oor_since = now
                    if self._oor_swap_volts is None and _volts_order_latch_oor(status.battery_voltage):
                        self._oor_swap_volts = status.battery_voltage
            if self.source is PowerSource.BENCH and self._source_refused is None:
                if self._sustained_bench_overvoltage(now):
                    self._latch_sustained_bench_overvoltage(now)
                elif self._oor_since is not None and now - self._oor_since >= BENCH_REGEN_WINDOW - 1e-9:
                    oor_v = self._sustained_oor_volts(status.battery_voltage)
                    full_charge, refused = self._oor_refusal(oor_v, sustained=True)
                    assert refused is not None
                    self._latch_bench_refusal(full_charge, refused, oor_volts=oor_v)
                elif self._confirm_hover_timed_out(now):
                    self._latch_bench_hover_timeout()
            elif not self._ever_saw_in_range_volts:
                if self._oor_since is not None and now - self._oor_since >= BENCH_REGEN_WINDOW - 1e-9:
                    oor_v = self._sustained_oor_volts(status.battery_voltage)
                    full_charge, refused = discharge_setting(self.source, oor_v, channel=self.channel)
                    assert refused is not None
                    self._latch_volts_order_oor(oor_v, full_charge, refused)
                elif (
                    self._confirm_oor_volts is not None
                    and _volts_order_latch_oor(self._confirm_oor_volts)
                    and self._confirm_elapsed >= BENCH_CONFIRM_TIMEOUT - 1e-9
                ):
                    oor_v = self._confirm_oor_volts
                    full_charge, refused = discharge_setting(self.source, oor_v, channel=self.channel)
                    assert refused is not None
                    self._latch_volts_order_oor(oor_v, full_charge, refused)
            if self._oor_latched_volts is not None and VOLTS_RANGE[0] <= status.battery_voltage <= VOLTS_RANGE[1]:
                self._latched_raw_volts = status.battery_voltage
                status = replace(status, battery_voltage=self._oor_latched_volts)
            else:
                self._latched_raw_volts = None
            self._contact = now
            self.latest = Report(status, now)
        if (
            self._setup_owed
            and self.source is PowerSource.BENCH
            and self._source_refused is None
            and not self._need_fresh_status
            and self.latest is not None
            and self._contact == now
        ):
            latest_v = self.latest.status.battery_voltage
            if VOLTS_RANGE[0] <= latest_v <= VOLTS_RANGE[1]:
                if latest_v <= BENCH_MAX_INPUT:
                    if (
                        self._confirm_low_since is None
                        and self._confirm_oor_volts is None
                        and self._confirm_high_alias_volts is None
                    ):
                        self._confirm_low_since = now
                else:
                    self._confirm_peak_high = (
                        latest_v
                        if self._confirm_peak_high is None
                        else max(self._confirm_peak_high, latest_v)
                    )
        fresh_verify = (
            self._need_fresh_status
            and self._fresh_status_since is not None
            and now - self._fresh_status_since <= BENCH_REGEN_WINDOW / 2.0 + 1e-9
        )
        if now - self._contact > BENCH_REGEN_WINDOW / 2.0 + 1e-9:
            if (
                self._high_volts_since is not None
                or self._confirm_low_since is not None
                or self._live_low_since is not None
                or self._oor_since is not None
                or self._pack_valid_since is not None
                or (self._baseline_sent and not fresh_verify)
            ):
                self._high_volts_since = None
                self._high_volts_min = None
                self._high_intervals.clear()
                self._live_low_since = None
                self._oor_since = None
                self._oor_swap_volts = None
                self._confirm_low_since = None
                if not fresh_verify:
                    self._baseline_sent = False
                self._pack_valid_since = None
                self._awaiting_confirm_query = False
        self._expire_reads(now)
        awaiting_confirm = self._setup_owed and self._awaiting_bench_confirm(now)
        if awaiting_confirm:
            assert self.latest is not None
            latest_v = self.latest.status.battery_voltage
            if not VOLTS_RANGE[0] <= latest_v <= VOLTS_RANGE[1]:
                when = "after silence" if self._recheck_source else "on re-setup"
                cause = (
                    "wrong VOLTS_ORDER"
                    if not self._ever_saw_in_range_volts and _volts_order_latch_oor(latest_v)
                    else "a telemetry fault"
                )
                self._confirm_error = (
                    f"power_source is bench, and the input reads {latest_v:.1f} V {when}: "
                    f"confirming whether this is a transient out-of-range glitch (< {BENCH_REGEN_WINDOW:g} s) or "
                    f"{cause} before writing the regen clamp"
                )
            elif (
                (
                    self._need_fresh_status
                    or now - self._contact > BENCH_REGEN_WINDOW / 2.0 + 1e-9
                    or (
                        self._confirm_low_since is not None
                        and self._contact - self._confirm_low_since >= BENCH_REGEN_WINDOW - 1e-9
                        and now > self._contact
                    )
                )
                and latest_v <= BENCH_MAX_INPUT
            ):
                self._confirm_error = (
                    "power_source is bench, and the last status reading is stale before re-setup: "
                    "waiting for a fresh input voltage reading before writing the 48.0 V bench clamp"
                )
            elif latest_v <= BENCH_MAX_INPUT:
                when = "after silence" if self._recheck_source else "on re-setup"
                if self._confirm_oor_volts is not None:
                    cause = (
                        "wrong VOLTS_ORDER"
                        if not self._ever_saw_in_range_volts and _volts_order_latch_oor(self._confirm_oor_volts)
                        else "a telemetry fault"
                    )
                    self._confirm_error = (
                        f"power_source is bench, and input read {self._confirm_oor_volts:.1f} V "
                        f"(outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V) {when} "
                        f"(currently {latest_v:.1f} V): confirming whether this was a transient out-of-range glitch "
                        f"(< {BENCH_REGEN_WINDOW:g} s) or {cause} before writing the 48.0 V bench clamp"
                    )
                elif self._confirm_peak_high is not None:
                    self._confirm_error = (
                        f"power_source is bench, and input voltage exceeded {BENCH_MAX_INPUT:.1f} V {when} "
                        f"(currently {latest_v:.1f} V): confirming input stays "
                        f"at or below {BENCH_MAX_INPUT:.1f} V for {BENCH_REGEN_WINDOW:g} s before writing the "
                        "48.0 V bench clamp"
                    )
                elif self._confirm_high_alias_volts is not None:
                    alias_v = self._confirm_high_alias_volts
                    swapped = _swapped_volts(alias_v)
                    assert swapped is not None
                    current = "" if latest_v == alias_v else f" (currently {latest_v:.1f} V)"
                    self._confirm_error = (
                        f"power_source is bench, and input read {alias_v:.1f} V {when}{current}, which matches a "
                        f"byte-swapped {swapped:.1f} V input (above {BENCH_MAX_INPUT:.1f} V) before VOLTS_ORDER is "
                        "confirmed: confirming byte order before writing the 48.0 V bench clamp"
                    )
                else:
                    self._confirm_error = (
                        f"power_source is bench, and input reads {latest_v:.1f} V {when}: "
                        f"confirming input stays at or below {BENCH_MAX_INPUT:.1f} V for {BENCH_REGEN_WINDOW:g} s "
                        "before writing the 48.0 V bench clamp"
                    )
            else:
                when = "after silence" if self._recheck_source else "on re-setup"
                self._confirm_error = (
                    f"power_source is bench, and the input reads {latest_v:.1f} V {when}: "
                    f"confirming whether this is a transient braking spike (< {BENCH_REGEN_WINDOW:g} s) or "
                    "a fitted pack before writing the regen clamp"
                )
            self._refresh_setup_error()
        elif (
            self._setup_send_error is None
            and not self._ever_saw_in_range_volts
            and self._confirm_oor_volts is not None
            and _volts_order_latch_oor(self._confirm_oor_volts)
        ):
            assert self.latest is not None
            latest_v = self.latest.status.battery_voltage
            self._confirm_error = (
                f"power_source is {self.source.value}, and input read {self._confirm_oor_volts:.1f} V "
                f"(outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V) (currently {latest_v:.1f} V): "
                f"confirming whether this was a transient out-of-range glitch (< {BENCH_REGEN_WINDOW:g} s) or "
                "wrong VOLTS_ORDER"
            )
            self._refresh_setup_error()
        elif self._confirm_high_alias_volts is not None:
            assert self.latest is not None
            latest_v = self.latest.status.battery_voltage
            alias_v = self._confirm_high_alias_volts
            swapped = _swapped_volts(alias_v)
            assert swapped is not None
            current = "" if latest_v == alias_v else f" (currently {latest_v:.1f} V)"
            self._confirm_error = (
                f"power_source is bench, and input read {alias_v:.1f} V{current}, which matches a byte-swapped "
                f"{swapped:.1f} V input (above {BENCH_MAX_INPUT:.1f} V) before VOLTS_ORDER is confirmed: "
                "confirming byte order (docs/build.md, C2)"
            )
            self._refresh_setup_error()
        elif self._confirm_error is not None:
            self._confirm_error = None
            self._refresh_setup_error()
        verify_blocks_setup = bool(self._verify_reads.keys() & {Param.DISCHARGE_VOLTAGE, Param.OVERCURRENT})
        board_fresh = (
            now - self._contact <= BENCH_REGEN_WINDOW / 2.0 + 1e-9
            or now - self._last_reply <= BENCH_REGEN_WINDOW / 2.0 + 1e-9
        )
        baseline_fresh = now - self._contact <= BENCH_REGEN_WINDOW / 2.0 + 1e-9 or fresh_verify
        if (
            self._setup_owed
            and not awaiting_confirm
            and self.latest is not None
            and not verify_blocks_setup
            and board_fresh
            and now - self._last_setup >= QUERY_EVERY
        ):
            self._set_up_again(self.latest.status, now)
        elif (
            self._setup_owed
            and awaiting_confirm
            and self.latest is not None
            and not verify_blocks_setup
            and not self._baseline_sent
            and baseline_fresh
            and now - self._last_baseline >= QUERY_EVERY
        ):
            self._send_bench_baseline(now)
        elif (
            self.verify_every is not None
            and not self._setup_owed
            and not self._reads
            and not self._verify_reads
            and self.latest is not None
            and now - self._contact <= self.silence
            and now - self._last_verify >= self.verify_every
        ):
            self._send_verify_reads(now)
        oor_recovering = self._confirm_oor_volts is not None
        if now - self._contact > self.query_after and now - self._last_query >= QUERY_EVERY:
            self._last_query = now
            try:
                self.bus.send(query_status())
            except BusError:
                pass  # the battery rules already damp the robot on the silence; the next query tries again
            else:
                self._awaiting_query_reply = True
                self._awaiting_confirm_query = False
        elif not self._awaiting_query_reply and (
            (
                self.source is PowerSource.BENCH
                and self._source_refused is None
                and (
                    (
                        (
                            self._high_volts_since is not None
                            or self._confirm_high_alias_volts is not None
                            or awaiting_confirm
                        )
                        and now - self._last_query >= BENCH_REGEN_WINDOW / 5.0 - 1e-9
                        and BENCH_REGEN_WINDOW / 4.0 - 1e-9 <= now - self._contact <= BENCH_REGEN_WINDOW / 2.0 + 1e-9
                    )
                    or (
                        self._need_fresh_status
                        and awaiting_confirm
                        and now - self._last_query
                        >= (
                            BENCH_REGEN_WINDOW / 5.0 - 1e-9
                            if fresh_verify
                            else QUERY_EVERY - 1e-9
                        )
                    )
                    or (
                        awaiting_confirm
                        and not self._need_fresh_status
                        and now - self._contact > BENCH_REGEN_WINDOW / 2.0 + 1e-9
                        and now - self._last_query >= QUERY_EVERY - 1e-9
                    )
                )
            )
            or (
                oor_recovering
                and (
                    (
                        now - self._last_query >= BENCH_REGEN_WINDOW / 5.0 - 1e-9
                        and BENCH_REGEN_WINDOW / 4.0 - 1e-9 <= now - self._contact <= BENCH_REGEN_WINDOW / 2.0 + 1e-9
                    )
                    or (
                        now - self._contact > BENCH_REGEN_WINDOW / 2.0 + 1e-9
                        and now - self._last_query >= QUERY_EVERY - 1e-9
                    )
                )
            )
            or (
                self._setup_owed
                and not awaiting_confirm
                and not board_fresh
                and now - self._last_query >= QUERY_EVERY - 1e-9
            )
        ):
            self._last_query = now
            try:
                self.bus.send(query_status())
            except BusError:
                pass
            else:
                self._awaiting_confirm_query = True
        if self.latest is not None and self.latest.voltage_untrusted != self.voltage_untrusted:
            self.latest = replace(self.latest, voltage_untrusted=self.voltage_untrusted)
        return self.latest

    def _persist_record(self, param: Param, rec: tuple[float | None, float, str]) -> None:
        if param is Param.DISCHARGE_VOLTAGE:
            kwargs: dict[str, tuple[float | None, float, str]] = {"clamp": rec}
        elif param is Param.OVERCURRENT:
            kwargs = {"trip": rec}
        else:
            raise ValueError(f"unsupported key-cycle parameter: {param!r}")
        self.key_cycle_owed = _merge_owed(self.key_cycle_owed, rec[2])
        try:
            record_key_cycle_owed(**kwargs, state_file=self._state_file, channel=self.channel)
        except OSError as error:
            self._persist_error = (
                f"could not persist pending power-board key-cycle record ({error}); shut the PC down and "
                "pull the XT90-S key for 5 s"
            )
            self._refresh_setup_error()

    def _reconcile_stale_record(self, param: Param, wanted: float) -> None:
        existing, _ = _read_state_raw(_resolve_state_file(self._state_file), channel=self.channel)
        rec = _stale_record_reason(param, existing, None, wanted, channel=self.channel)
        if rec is not None:
            self._persist_record(param, rec)

    def _record_after_write(self, param: Param, wanted: float) -> None:
        """Persist any cached periodic verify mismatch against the actual written `wanted` target right after
        `WRITE_PARAM` leaves `bus.send()`, or reconcile a pre-existing stale disk record if none is owed."""
        verify_stored = self._verify_stored.pop(param, None)
        if verify_stored is not None:
            check_owed = key_cycle_owed if param is Param.DISCHARGE_VOLTAGE else trip_cycle_owed
            owed = check_owed(verify_stored, wanted, channel=self.channel)
            if owed is not None:
                self._persist_record(param, (_record_stored(param, verify_stored), wanted, owed))
                return
        self._reconcile_stale_record(param, wanted)

    def _read_reply(self, frame: Frame, now: float) -> None:
        """A reply to a read sent ahead of the last re-setup's writes or a periodic verification probe."""
        for param, queue in list(self._reads.items()):
            matched, stored = _decode_param_reply(frame, param)
            if not matched or stored is None:
                continue
            self._last_reply = now
            read = queue.popleft()
            if not queue:
                del self._reads[param]
            written_reads = [entry for entry in (read, *queue) if entry.written]
            if read.written and queue:
                # Conserve unanswered written-read slots across sequence-ID-free FIFO replies when `[written=True,
                # written=False]` entries overlap (e.g. a dropped or delayed baseline reply followed by a `BusError`-
                # aborted re-setup write): promote the first unwritten entry using only an actually-written target
                # (`written_reads[-1].wanted`), never promoting an aborted `BusError` entry's target or regressing a
                # newer written target behind an older one.
                for entry in queue:
                    if not entry.written:
                        entry.written = True
                        entry.wanted = written_reads[-1].wanted
                        break
            if not written_reads:
                return
            # Evaluate every distinct written target oldest-to-newest (ending on the newest write): because CAN
            # replies carry no sequence ID, checking older targets too is fail-closed when `stored` matches the
            # newest target yet differs from an earlier overlapping write (e.g. `[50.4, 48.0]` with reply `48.0`
            # still records an unacknowledged intermediate write and reconciles `state_file` to the newest target
            # `48.0`), while also catching any write whose target differs from `stored` when an earlier read dropped.
            targets: list[float] = []
            for entry in reversed(written_reads):
                if not any(abs(entry.wanted - seen) <= CLAMP_TOLERANCE for seen in targets):
                    targets.append(entry.wanted)
            targets.reverse()
            check_owed = key_cycle_owed if param is Param.DISCHARGE_VOLTAGE else trip_cycle_owed
            for wanted in targets:
                owed = check_owed(stored, wanted, channel=self.channel)
                if owed is not None:
                    rec: tuple[float | None, float, str] | None = (_record_stored(param, stored), wanted, owed)
                else:
                    existing, _ = _read_state_raw(_resolve_state_file(self._state_file), channel=self.channel)
                    rec = _stale_record_reason(
                        param, existing, _record_stored(param, stored), wanted, channel=self.channel
                    )
                if rec is not None:
                    self._persist_record(param, rec)
            return
        for param, (expected, _) in list(self._verify_reads.items()):
            matched, stored = _decode_param_reply(frame, param)
            if not matched or stored is None:
                continue
            self._last_reply = now
            del self._verify_reads[param]
            if not _is_valid_param_value(param, stored):
                mismatch = True
            elif param in FLOAT_PARAMS:
                mismatch = abs(float(stored) - float(expected)) > CLAMP_TOLERANCE
            else:
                mismatch = stored != expected
            if mismatch:
                if param in (Param.DISCHARGE_VOLTAGE, Param.OVERCURRENT):
                    self._verify_stored[param] = float(stored)
                self._setup_owed = True
                self._restart_detected = True
                if self.source is PowerSource.BENCH and self._source_refused is None and now > self._contact:
                    if not self._need_fresh_status:
                        self._fresh_status_since = now
                    self._need_fresh_status = True
            else:
                self._verify_stored.pop(param, None)
            return

    def _prepare_pre_write_read(self, param: Param, wanted: float, now: float) -> _PendingRead:
        """Always send a fresh pre-write `READ_PARAM` for `param` and append it to the per-param FIFO queue.

        Queueing every pre-write read ensures `< READ_REPLY_TIMEOUT` handoffs between `_send_bench_baseline()` and
        `_set_up_again()` never skip a pre-write read (which would overwrite a sub-silence brownout to factory
        `60.0 V` / `80.0 A` blind) and never clobber an earlier unanswered `written=True` entry (preserving both
        late `key_cycle_owed` replies and `readback_lost` expiry)."""
        self.bus.send(read_param(param))
        pending = _PendingRead(wanted=wanted, sent_at=now, written=False)
        self._reads.setdefault(param, deque()).append(pending)
        return pending

    def _send_bench_baseline(self, now: float) -> None:
        """Apply the clamp-independent safety baseline (`0x8001` branch overcurrent trip, `0x6004 = 1` RF-off,
        `auto_report(True)`) immediately while `0x8003` awaits `PowerSource.BENCH` voltage confirmation so a
        restarted board never lingers at its 80 A factory trip, RF remote enabled, or auto-report off."""
        assert self._source_refused is None
        self._last_baseline = now
        self._verify_reads.clear()
        try:
            pending_trip = self._prepare_pre_write_read(Param.OVERCURRENT, self.overcurrent, now)
            baseline_frames = _setup_frames(FULL_CHARGE[PowerSource.PACK], self.overcurrent)[1:]
            for idx, frame in enumerate(baseline_frames):
                self.bus.send(frame)
                if idx == 0:
                    pending_trip.written = True
                    self._record_after_write(Param.OVERCURRENT, self.overcurrent)
        except BusError as error:
            self._last_setup = now
            self._setup_send_error = (
                f"the power board came back but its setup could not be sent ({error}); trying again every "
                f"{QUERY_EVERY:g} s"
            )
            self._refresh_setup_error()
            return
        self._baseline_sent = True
        self._setup_send_error = None
        self._refresh_setup_error()

    def _set_up_again(self, status: Status, now: float) -> None:
        self._last_setup = now
        self._last_verify = now
        self._verify_reads.clear()
        if self._source_refused is not None:
            full_charge, refused = self._expected_clamp, self._source_refused
        elif not VOLTS_RANGE[0] <= status.battery_voltage <= VOLTS_RANGE[1]:
            full_charge, refused = self._oor_refusal(status.battery_voltage)
        elif (
            not self._ever_saw_in_range_volts
            and self._confirm_oor_volts is not None
            and _volts_order_latch_oor(self._confirm_oor_volts)
        ):
            full_charge, refused = self._oor_refusal(self._confirm_oor_volts)
        elif self._recheck_source:
            full_charge, refused = discharge_setting(
                self.source,
                status.battery_voltage,
                channel=self.channel,
                volts_order_verified=self._ever_saw_in_range_volts,
            )
        else:
            full_charge, refused = self._expected_clamp, self._source_refused
        if refused is not None:
            self._expected_clamp = full_charge
            self._source_refused = refused
            self._recheck_source = False
        try:
            # Read both settings before writing them, as configure does (M9: the trip was never read back here). This
            # runs inside a control period, so the replies are not waited for: poll parses them when they arrive.
            # Each read is awaited from the moment it is sent (Neon re-check 2026-12-02, tk1-control-3 R3-1), and
            # `_prepare_pre_write_read()` queues a fresh FIFO entry per write so `< READ_REPLY_TIMEOUT` baseline/setup
            # handoffs neither skip pre-write reads (catching sub-silence brownouts to factory 60.0 V / 80.0 A) nor
            # clobber earlier in-flight `written=True` reads.
            targets = ((Param.DISCHARGE_VOLTAGE, full_charge), (Param.OVERCURRENT, self.overcurrent))
            pending_reads = [self._prepare_pre_write_read(param, wanted, now) for param, wanted in targets]
            for idx, frame in enumerate(_setup_frames(full_charge, self.overcurrent)):
                self.bus.send(frame)
                if idx < len(targets):
                    param, wanted = targets[idx]
                    pending_reads[idx].written = True
                    self._record_after_write(param, wanted)
        except BusError as error:
            self._baseline_sent = False
            self._last_baseline = now
            if self.source is PowerSource.BENCH and self._source_refused is None:
                self._confirm_low_since = None
            send_err = (
                f"the power board came back but its setup could not be sent ({error}); trying again every "
                f"{QUERY_EVERY:g} s"
            )
            self._setup_send_error = _merge_owed(self._source_refused, send_err)
            self._confirm_error = None
            self._refresh_setup_error()
            return
        self._setup_owed = False
        self._recheck_source = False
        self._queried_replies = 0
        self._awaiting_query_reply = False
        self._awaiting_confirm_query = False
        self._need_fresh_status = False
        self._fresh_status_since = None
        if refused is None and self.source is PowerSource.BENCH:
            self._clear_bench_confirm_state()
        self._baseline_sent = False
        self._expected_clamp = full_charge
        self._source_refused = refused
        self.resetups += 1
        if self._restart_detected:
            self._restart_detected = False
            self.restarts += 1
        self._setup_send_error = refused
        self._confirm_error = None
        self._refresh_setup_error()


def parse_status(frame: Frame) -> Status | None:
    kind = (frame.can_id >> 24) & 0x1F
    if kind != Type.STATUS or len(frame.data) < 8:  # a short frame raised in the control loop (Neon 2026-12-02, M9)
        return None
    data = frame.data
    fault_bits = int.from_bytes(data[5:8], "little")
    shift, mask = CURRENT_SLICE
    return Status(
        battery_voltage=struct.unpack_from(VOLTS_ORDER, data, 0)[0] / 100.0,
        motor_voltage=struct.unpack_from(VOLTS_ORDER, data, 2)[0] / 100.0,
        current=((frame.can_id >> shift) & mask) / 100.0,
        temperature=float(data[4]),
        motor_power_on=bool(fault_bits & (1 << 22)),
        faults=tuple(name for bit, name in enumerate(FAULTS) if fault_bits & (1 << bit)),
    )


def status_frame(status: Status) -> Frame:
    """The frame the board sends. Used by the simulated robot and tests."""
    fault_bits = sum(1 << FAULTS.index(name) for name in status.faults) | (
        (1 << 22) if status.motor_power_on else 0
    )
    data = struct.pack(VOLTS_ORDER + "H", round(status.battery_voltage * 100), round(status.motor_voltage * 100))
    data += bytes([round(status.temperature)]) + fault_bits.to_bytes(3, "little")
    shift, mask = CURRENT_SLICE
    current = round(status.current * 100) & mask
    header = (POWER_ID << 16) | current if shift == 0 else (current << shift) | HOST_ID
    return Frame((Type.STATUS << 24) | header, data)
