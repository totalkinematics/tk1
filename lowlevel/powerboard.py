"""RobStride power board on its own CAN bus (the CAN hub's fifth channel).

Source: power board manual V1.3, chapter 7. Identifier layout as for the actuators:
bits 28..24 type, 23..8 data area 2, 7..0 target address (the board's POWER_ID, 0xAA from the factory).

Two details the manual leaves ambiguous are settled at commissioning step C2: the byte order of the status
voltages (VOLTS_ORDER, one constant that C2 records from the raw log) and the scale of the total current in data
area 2 (taken as 0.01 A per count).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, IntEnum

from lowlevel.bus import Bus, BusError, Frame
from lowlevel.safety import BOARD_TRIP_FAULTS, LIMITS
from spec.robot import Body

POWER_ID = 0xAA
ON, OFF = 0xA1, 0xA0
VOLTS_ORDER = "<H"
"""The byte order of the two voltages in a status frame: "<H" is low byte first, ">H" high byte first. The manual
gives low byte first for parameters (V1.3, page 15) and nothing for the status frame (page 10). C2 records it: with
48.0 V on the input, a status frame in C1's `power-raw` log begins `c0 12` for low byte first and `12 c0` for high.
Set it from that log before C7 fits the packs.

The parser used to try both orders and keep whichever gave 15 to 70 V. Every voltage the bench supply makes parses
right in both, so nothing showed the guess was wrong, and on a pack a high-first board would have misread sixteen
narrow bands: 38.6 V read as 41 to 69 V, which clears the battery cut latch (Fable R4 R4-PW-3)."""
VOLTS_RANGE = LIMITS.battery_volts_range
"""No input the board runs on reads outside this. With the wrong VOLTS_ORDER, 48.0 V reads 491.7 V."""
CURRENT_SLICE: tuple[int, int] = (8, 0xFFFF)
"""(bit_shift, bit_mask) of the Type 03 status frame's current field (0.01 A per count) inside the 29-bit CAN ID.
Set from C2's inspection of logs/power/c1_raw.csv:
  - 0x03____AA / 0x03____FD (POWER_ID in bits 0..7): (8, 0xFFFF) — bits 8..23 (default)
  - 0x03AA____ (POWER_ID in bits 16..23, manual V1.3 p. 10 header): (0, 0xFFFF) — bits 0..15
  - 0x03__FEAA (8-bit field in bits 16..23): (16, 0xFF)"""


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


OVERCURRENT_RANGE = (10.0, 80.0)
"""Amps the board accepts for its branch overcurrent trip, 0x8001 (manual V1.3, page 16). It ships at the top."""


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


def discharge_setting(source: PowerSource, input_volts: float | None) -> tuple[float, str | None]:
    """The full-charge value to write for `source` at the measured input, and the reason to refuse, if any.

    The pack setting is the fallback whenever the bench setting cannot be trusted: on the supply it only risks
    latching the supply off when an arm brakes, while the bench setting on a full pack never stops dumping.
    """
    if input_volts is not None and not VOLTS_RANGE[0] <= input_volts <= VOLTS_RANGE[1]:
        # Checked for the packs too: decoded wrongly, a flat pack reads hundreds of volts and nothing cuts it (Neon
        # review 2026-12-02, M9 #16)
        return FULL_CHARGE[PowerSource.PACK], (
            f"the input reads {input_volts:.1f} V, which no supply on this robot makes: the status frame's voltages "
            f"are probably not in the byte order lowlevel.powerboard.VOLTS_ORDER names ({VOLTS_ORDER!r}). Read the "
            "first two data bytes of a status frame from `sysid.bench power-raw` and set it (docs/build.md, C2)"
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
    bus: Bus, param: Param, now: Callable[[], float], sleep: Callable[[float], None], timeout: float = 1.0
) -> float | int | None:
    """One stored parameter as the board reports it, or None without a reply. It only reads. A reply queued from an
    earlier read is dropped first, as read_status drops old reports."""
    _drain(bus)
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


OVERCURRENT_TEST = OVERCURRENT_RANGE[0]
"""C1's test value, the lowest the board takes and far from the 80 A it ships with."""


def overcurrent_test(bus: Bus, now: Callable[[], float], sleep: Callable[[float], None]) -> ClampTest:
    """C1, board alone: write OVERCURRENT_TEST to the branch overcurrent trip and read it back. Whether the board
    keeps it through a key cycle is `power-read-clamp` after one; `power-setup` then writes the robot's value."""
    bus.send(write_param(Param.OVERCURRENT, OVERCURRENT_TEST))
    sleep(0.1)
    return ClampTest(OVERCURRENT_TEST, read_setting(bus, Param.OVERCURRENT, now, sleep))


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
            # A wrong VOLTS_ORDER reads a flat pack as hundreds of volts, past the flat-pack check (tk1-control-3 R3-5)
            raise PackLow(
                f"the pack reads {before.battery_voltage:.1f} V, outside {VOLTS_RANGE[0]:g} to {VOLTS_RANGE[1]:g} V: "
                "the board's voltage is not being read right (VOLTS_ORDER). Motor power stays off"
            )
        if before.battery_voltage < PACK_LOW:
            # The daemon switches motor power off on a flat pack and its latch dies with the daemon, so the board's own
            # reading decides here (Fable R3 R3-SW-8). A board that gives no status is not refused: nothing is known.
            raise PackLow(
                f"the pack reads {before.battery_voltage:.1f} V, under {PACK_LOW:.1f} V: motor power stays off. Pull the "
                "XT90-S key and charge both packs (docs/build.md section 11)"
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
    if not stops_released():
        raise StopActive(STOP_ACTIVE)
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
) -> Status | None:
    """Ask the board to clear its faults and switch motor power back on, then read its status, through power_on.

    The manual calls an e-stop unrecoverable without reapplying input power. Whether this frame restores the branches
    anyway is learnt at commissioning step C1; the status returned says which.
    """
    return power_on(bus, now, sleep, stops_released=stops_released, clear_faults=True, settle=settle)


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


def trip_cycle_owed(stored: float | None, wanted: float) -> str | None:
    """As key_cycle_owed, for the branch overcurrent trip: the board held `stored` before `wanted` was written."""
    if stored is None or abs(stored - wanted) <= CLAMP_TOLERANCE:
        return None
    return (
        f"the power board's branch overcurrent trip was {stored:g} A and {wanted:g} A was written. The old trip may "
        "act until the board is power-cycled: shut the PC down and pull the XT90-S key for 5 s (docs/build.md "
        "section 12)"
    )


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

    @property
    def answered(self) -> bool:
        """The board answered the status and both reads (Neon re-check 2026-12-02, tk1-control-3, base note)."""
        return None not in (self.input_volts, self.stored, self.overcurrent_stored)

    @property
    def key_cycle_owed(self) -> str | None:
        owed = (
            key_cycle_owed(self.stored, self.full_charge),
            trip_cycle_owed(self.overcurrent_stored, self.overcurrent),
        )
        return " Also: ".join(reason for reason in owed if reason) or None


def configure(
    bus: Bus, source: PowerSource, now: Callable[[], float], sleep: Callable[[float], None], *, overcurrent: float
) -> Setup:
    """Measure the input, read the clamp and the branch overcurrent trip the board holds, write the clamp for
    `source` and `overcurrent` (overcurrent_setting of the body), and return what was held and what was written.

    Reading before writing is what lets the caller say that a key cycle is owed (Fable R3 R3-PW-10).
    Raises PowerSetupRefused when `source` does not fit the measurement, after writing the safe setting.
    """
    status = read_status(bus, now, sleep)
    full_charge, refused = discharge_setting(source, None if status is None else status.battery_voltage)
    stored = read_discharge_voltage(bus, now, sleep)
    trip = read_setting(bus, Param.OVERCURRENT, now, sleep)
    for frame in _setup_frames(full_charge, overcurrent):
        bus.send(frame)
    if refused is not None:
        raise PowerSetupRefused(refused)
    return Setup(full_charge, stored, overcurrent, trip, None if status is None else status.battery_voltage)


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
    may have restarted and lost the regen clamp, the branch overcurrent trip, the RF remote setting and auto-report:
    the setup frames go out again, with the clamp chosen afresh from the input that report measures. A setup the bus
    refused is owed until one goes out, tried again every QUERY_EVERY seconds: one full transmit queue left a restarted
    board at its 80 A factory trip for good (Neon review 2026-12-02, M9). Once the board has been quiet for `query_after`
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
        *,
        overcurrent: float,
        answered: bool = True,
    ) -> None:
        self.bus, self.source, self._now, self.silence = bus, source, now, silence
        self.overcurrent = overcurrent
        """The branch overcurrent trip written again with the clamp when the board restarts."""
        self.query_after = silence if query_after is None else query_after
        self.key_cycle_owed = key_cycle_owed
        """Set when the clamp the board held differed from the one written, at start (from `configure`) or after a
        restart: the old clamp may act until the key is pulled. Kept until the daemon restarts."""
        self._reads: dict[Param, float] = {}
        """The clamp and the trip written at the last re-setup, while the board's replies to the reads sent ahead of
        them are still awaited."""
        self._setup_owed = False
        """A report ended a silence and the setup has not gone out since."""
        self._last_setup = -math.inf
        self.latest: Report | None = None
        self.restarts = 0
        """Times the setup frames were sent again after a silence."""
        self.setup_error: str | None = None
        """Why the last re-setup did not go as configured: a bus that refused it, or a bench setting refused for the
        measured input (the pack setting was written instead)."""
        self._contact = now() if answered else -math.inf
        """The last report, or start: configure() has just talked to the board. If it did not answer configure's
        reads, its first report owes the setup and the read-back, as after a silence: a board that came up within
        `silence` kept the trip it held, unread (Neon re-check 2026-12-02, tk1-control-3, base note)."""
        self._last_query = -math.inf

    def now(self) -> float:
        """Current time on the monitor's clock."""
        return self._now()

    def poll(self) -> Report | None:
        now = self._now()
        for frame in self.bus.receive():
            status = parse_status(frame)
            if status is None:
                self._read_reply(frame)
                continue
            if now - self._contact > self.silence:
                self._setup_owed = True
            self._contact = now
            self.latest = Report(status, now)
        if self._setup_owed and self.latest is not None and now - self._last_setup >= QUERY_EVERY:
            self._set_up_again(self.latest.status, now)
        if now - self._contact > self.query_after and now - self._last_query >= QUERY_EVERY:
            self._last_query = now
            try:
                self.bus.send(query_status())
            except BusError:
                pass  # the battery rules already damp the robot on the silence; the next query tries again
        return self.latest

    def _read_reply(self, frame: Frame) -> None:
        """A reply to a read sent ahead of the last re-setup's writes: what the board held before them."""
        for param, wanted in list(self._reads.items()):
            stored = parse_param(frame, param)
            if stored is None:
                continue
            del self._reads[param]
            owed = (key_cycle_owed if param is Param.DISCHARGE_VOLTAGE else trip_cycle_owed)(stored, wanted)
            if owed is not None and owed not in (self.key_cycle_owed or ""):
                self.key_cycle_owed = owed if self.key_cycle_owed is None else f"{self.key_cycle_owed} Also: {owed}"

    def _set_up_again(self, status: Status, now: float) -> None:
        self._last_setup = now
        full_charge, refused = discharge_setting(self.source, status.battery_voltage)
        try:
            # Read both settings before writing them, as configure does (M9: the trip was never read back here). This
            # runs inside a control period, so the replies are not waited for: poll parses them when they arrive.
            # Each read is awaited from the moment it is sent: a bus that refused a later frame, after the writes went
            # out, dropped the replies, and the retry read back what had just been written (Neon re-check 2026-12-02,
            # tk1-control-3 R3-1). A read still awaited from a refused try keeps its place.
            for param, wanted in ((Param.DISCHARGE_VOLTAGE, full_charge), (Param.OVERCURRENT, self.overcurrent)):
                self.bus.send(read_param(param))
                self._reads.setdefault(param, wanted)
            for frame in _setup_frames(full_charge, self.overcurrent):
                self.bus.send(frame)
        except BusError as error:
            self.setup_error = (
                f"the power board came back but its setup could not be sent ({error}); trying again every "
                f"{QUERY_EVERY:g} s"
            )
            return
        self._setup_owed = False
        self.restarts += 1
        self.setup_error = refused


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
    header = (POWER_ID << 16) | current if shift == 0 else (current << shift) | 0xFD
    return Frame((Type.STATUS << 24) | header, data)
