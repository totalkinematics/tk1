"""RobStride power board on its own CAN bus (the CAN hub's fifth channel).

Source: power board manual V1.3, chapter 7. Identifier layout as for the actuators:
bits 28..24 type, 23..8 data area 2, 7..0 target address (the board's POWER_ID, 0xAA from the factory).

Two details the manual leaves ambiguous are handled defensively and checked at commissioning step C2:
the byte order of the status voltages (read whichever order gives a voltage inside the board's 20..65 V
range), and the scale of the total current in data area 2 (taken as 0.01 A per count).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, IntEnum

from lowlevel.bus import Bus, BusError, Frame
from lowlevel.safety import LIMITS

POWER_ID = 0xAA
ON, OFF = 0xA1, 0xA0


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


class PowerSetupRefused(RuntimeError):
    """The configured power source does not match what the board measures. The safe setting was written anyway."""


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


def parse_param(frame: Frame, param: Param) -> float | int | None:
    """The value in the board's reply to `read_param(param)`: the index in bytes 0 to 1 and the data in bytes 4 to 7,
    low byte first, as the manual shows it (V1.3, page 15) and as a write is laid out. Decoded as `write_param` packs
    that parameter. C1's `power-raw` log records the real reply."""
    if frame.can_id >> 24 != Type.READ_PARAM or len(frame.data) < 8:
        return None
    if struct.unpack_from("<H", frame.data)[0] != param:
        return None
    return struct.unpack_from("<f" if param in FLOAT_PARAMS else "<I", frame.data, 4)[0]


def _setup_frames(full_charge: float) -> list[Frame]:
    """Sent once at start: set the regen clamp, disable the board's RF remote, stream status."""
    return [
        write_param(Param.DISCHARGE_VOLTAGE, full_charge),
        write_param(Param.REMOTE_CONTROL, 1),
        auto_report(True),
    ]


def discharge_setting(source: PowerSource, input_volts: float | None) -> tuple[float, str | None]:
    """The full-charge value to write for `source` at the measured input, and the reason to refuse, if any.

    The pack setting is the fallback whenever the bench setting cannot be trusted: on the supply it only risks
    latching the supply off when an arm brakes, while the bench setting on a full pack never stops dumping.
    """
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
    return FULL_CHARGE[PowerSource.BENCH], None


def read_status(
    bus: Bus, now: Callable[[], float], sleep: Callable[[float], None], timeout: float = 1.0
) -> Status | None:
    """Ask the board for its status and wait up to `timeout` seconds for it."""
    bus.send(query_status())
    deadline = now() + timeout
    while now() < deadline:
        for frame in bus.receive():
            status = parse_status(frame)
            if status is not None:
                return status
        sleep(0.01)
    return None


def read_setting(
    bus: Bus, param: Param, now: Callable[[], float], sleep: Callable[[float], None], timeout: float = 1.0
) -> float | int | None:
    """One stored parameter as the board reports it, or None without a reply. It only reads."""
    bus.send(read_param(param))
    deadline = now() + timeout
    while now() < deadline:
        for frame in bus.receive():
            value = parse_param(frame, param)
            if value is not None:
                return value
        sleep(0.01)
    return None


def read_discharge_voltage(
    bus: Bus, now: Callable[[], float], sleep: Callable[[float], None], timeout: float = 1.0
) -> float | None:
    """The full-charge voltage the regen clamp is set to, as the board reports it, or None without a reply."""
    return read_setting(bus, Param.DISCHARGE_VOLTAGE, now, sleep, timeout)


CLAMP_TEST_FULL_CHARGE = 45.0
"""C1's test value: the board dumps above 51 V and stops at 47 V, so trimming the bench supply from 48 to 52 V
starts a dump only if the write took, and the bench setting (dump from 54.2 V) would not."""


@dataclass(frozen=True)
class ClampTest:
    written: float
    read_back: float | None

    @property
    def took(self) -> bool:
        return self.read_back is not None and math.isclose(self.read_back, self.written, abs_tol=0.05)


def clamp_test(bus: Bus, now: Callable[[], float], sleep: Callable[[float], None]) -> ClampTest:
    """C1's discriminating test, on the bench supply only: write CLAMP_TEST_FULL_CHARGE and read it back.

    Refuses, writing nothing, unless the input reads as the bench supply: with a pack fitted, a dump from 51 V sits
    inside the regen range. Afterwards `power-setup --source bench` writes the bench setting again.
    """
    status = read_status(bus, now, sleep)
    _, refused = discharge_setting(PowerSource.BENCH, None if status is None else status.battery_voltage)
    if refused is not None:
        raise PowerSetupRefused(refused)
    bus.send(write_param(Param.DISCHARGE_VOLTAGE, CLAMP_TEST_FULL_CHARGE))
    sleep(0.1)
    return ClampTest(CLAMP_TEST_FULL_CHARGE, read_discharge_voltage(bus, now, sleep))


class StopActive(RuntimeError):
    """A stop control is still active, or its state is unknown, so motor power was not asked for."""


class PackLow(RuntimeError):
    """The pack reads too low to stand on, so motor power was not asked for."""


def clear_faults(
    bus: Bus,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    *,
    stops_released: Callable[[], bool],
    settle: float = 0.5,
) -> Status | None:
    """Ask the board to clear its faults and switch motor power back on, then read its status.

    `stops_released` is asked immediately before the frame goes out. It must say the e-stop is released and the RC
    transmitter is on and at run; otherwise this raises StopActive and sends nothing. It has no default, so no caller
    switches motor power back on without checking the stops. The board may refuse during a stop on its own, but that
    is unverified, and this is the operator's gate in front of it.

    The manual calls an e-stop unrecoverable without reapplying input power. Whether this frame restores the branches
    anyway is learnt at commissioning step C1; the status returned says which.
    """
    if not stops_released():
        raise StopActive("the e-stop is pressed, the transmitter is off or not at run, or the stop state is unknown")
    before = read_status(bus, now, sleep)
    if before is not None and before.battery_voltage < PACK_LOW:
        # The daemon switches motor power off on a flat pack and its latch dies with the daemon, so the board's own
        # reading decides here (Fable R3 R3-SW-8). A board that gives no status is not refused: nothing is known.
        raise PackLow(
            f"the pack reads {before.battery_voltage:.1f} V, under {PACK_LOW:.1f} V: motor power stays off. Pull the "
            "XT90-S key and charge both packs (docs/build.md section 11)"
        )
    bus.send(control(motor_power=True, clear_faults=True))
    sleep(settle)
    return read_status(bus, now, sleep)


CLAMP_TOLERANCE = 0.05
"""Volts by which a stored full-charge setting may differ from the wanted one and still count as the same."""


def key_cycle_owed(stored: float | None, wanted: float) -> str | None:
    """What to tell the operator when the board held `stored` before `wanted` was written, or None if they agree.

    The board's newer manual says parameter writes act after a power cycle; whether this board's do is C1's clamp
    test. Until C1 shows they act at once, a changed setting may leave the old clamp acting: bench after pack clamps
    from 56.4 V, above the bench supply's lowest overvoltage trip. A read with no reply is unknown, not changed: the
    reply's layout is itself unmeasured until C1, and a refusal keyed on it could never clear.
    """
    if stored is None or abs(stored - wanted) <= CLAMP_TOLERANCE:
        return None
    return (
        f"the power board's full-charge setting was {stored:.1f} V and {wanted:.1f} V was written (regen dump from "
        f"{wanted + DUMP_START:.1f} V). The old clamp may act until the board is power-cycled: shut the PC down and "
        "pull the XT90-S key for 5 s (docs/build.md section 12)"
    )


@dataclass(frozen=True)
class Setup:
    full_charge: float
    """The full-charge value written."""
    stored: float | None
    """What the board held before the write, or None if it did not answer the read."""

    @property
    def key_cycle_owed(self) -> str | None:
        return key_cycle_owed(self.stored, self.full_charge)


def configure(
    bus: Bus, source: PowerSource, now: Callable[[], float], sleep: Callable[[float], None]
) -> Setup:
    """Measure the input, read the clamp the board holds, write the clamp for `source`, and return both values.

    Reading before writing is what lets the caller say that a key cycle is owed (Fable R3 R3-PW-10).
    Raises PowerSetupRefused when `source` does not fit the measurement, after writing the safe setting.
    """
    status = read_status(bus, now, sleep)
    full_charge, refused = discharge_setting(source, None if status is None else status.battery_voltage)
    stored = read_discharge_voltage(bus, now, sleep)
    for frame in _setup_frames(full_charge):
        bus.send(frame)
    if refused is not None:
        raise PowerSetupRefused(refused)
    return Setup(full_charge, stored)


QUERY_EVERY = 1.0
"""Seconds between status queries while the board is silent. A board that restarted may have auto-report off, so
without a query it would never report again."""


@dataclass(frozen=True)
class Report:
    status: Status
    time: float
    """When it arrived, on the monitor's clock."""


class Monitor:
    """Reads the board's status reports and sets the board up again after it restarts (Fable R2 PWR-05).

    A report that arrives after more than `silence` seconds without one (or without one since start) means the board
    may have restarted and lost the regen clamp, the RF remote setting and auto-report: the setup frames go out again,
    with the clamp chosen afresh from the input that report measures. Once the board has been quiet for `query_after`
    seconds it is queried every QUERY_EVERY seconds: `query_after` is shorter than `silence`, so one lost report is
    asked for before the supervisor's battery rule, which trips at the same `silence`, damps the robot (Fable R4
    R4-SW-10). A gap the PC caused (a stalled daemon) only re-sends the same settings, which is harmless.
    """

    def __init__(
        self,
        bus: Bus,
        source: PowerSource,
        now: Callable[[], float],
        silence: float,
        key_cycle_owed: str | None = None,
        query_after: float | None = None,
    ) -> None:
        self.bus, self.source, self._now, self.silence = bus, source, now, silence
        self.query_after = silence if query_after is None else query_after
        self.key_cycle_owed = key_cycle_owed
        """Set when the clamp the board held differed from the one written, at start (from `configure`) or after a
        restart: the old clamp may act until the key is pulled. Kept until the daemon restarts."""
        self._clamp_wanted: float | None = None
        """The value written at the last re-setup while the board's reply to the read before it is still awaited."""
        self.latest: Report | None = None
        self.restarts = 0
        """Times the setup frames were sent again after a silence."""
        self.setup_error: str | None = None
        """Why the last re-setup did not go as configured: a bus that refused it, or a bench setting refused for the
        measured input (the pack setting was written instead)."""
        self._contact = now()
        """The last report, or start: configure() has just talked to the board."""
        self._last_query = -math.inf

    def poll(self) -> Report | None:
        now = self._now()
        for frame in self.bus.receive():
            status = parse_status(frame)
            if status is None:
                stored = parse_param(frame, Param.DISCHARGE_VOLTAGE)
                if stored is not None and self._clamp_wanted is not None:
                    # the reply to the read sent ahead of the last re-setup's write: what the board held before it
                    self.key_cycle_owed = key_cycle_owed(stored, self._clamp_wanted) or self.key_cycle_owed
                    self._clamp_wanted = None
                continue
            if now - self._contact > self.silence:
                self._set_up_again(status)
            self._contact = now
            self.latest = Report(status, now)
        if now - self._contact > self.query_after and now - self._last_query >= QUERY_EVERY:
            self._last_query = now
            try:
                self.bus.send(query_status())
            except BusError:
                pass  # the battery rules already damp the robot on the silence; the next query tries again
        return self.latest

    def _set_up_again(self, status: Status) -> None:
        full_charge, refused = discharge_setting(self.source, status.battery_voltage)
        try:
            # Read before writing, as configure does. This runs inside a control period, so the reply is not waited
            # for: poll parses it when it arrives.
            for frame in (read_param(Param.DISCHARGE_VOLTAGE), *_setup_frames(full_charge)):
                self.bus.send(frame)
            self._clamp_wanted = full_charge
        except BusError as error:
            self.setup_error = f"the power board came back but its setup could not be sent: {error}"
            return
        self.restarts += 1
        self.setup_error = refused


def _volts(raw: bytes) -> float:
    for order in ("<H", ">H"):
        value = struct.unpack(order, raw)[0] / 100.0
        if 15.0 <= value <= 70.0:
            return value
    return struct.unpack("<H", raw)[0] / 100.0


def parse_status(frame: Frame) -> Status | None:
    kind = (frame.can_id >> 24) & 0x1F
    if kind != Type.STATUS:
        return None
    data = frame.data
    fault_bits = int.from_bytes(data[5:8], "little")
    return Status(
        battery_voltage=_volts(data[0:2]),
        motor_voltage=_volts(data[2:4]),
        current=((frame.can_id >> 8) & 0xFFFF) / 100.0,
        temperature=float(data[4]),
        motor_power_on=bool(fault_bits & (1 << 22)),
        faults=tuple(name for bit, name in enumerate(FAULTS) if fault_bits & (1 << bit)),
    )


def status_frame(status: Status) -> Frame:
    """The frame the board sends. Used by the simulated robot and tests."""
    fault_bits = sum(1 << FAULTS.index(name) for name in status.faults) | (
        (1 << 22) if status.motor_power_on else 0
    )
    data = struct.pack("<HH", round(status.battery_voltage * 100), round(status.motor_voltage * 100))
    data += bytes([round(status.temperature)]) + fault_bits.to_bytes(3, "little")
    current = round(status.current * 100) & 0xFFFF
    return Frame((Type.STATUS << 24) | (current << 8) | 0xFD, data)
