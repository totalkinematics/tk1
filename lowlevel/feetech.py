"""Feetech STS3215 bus servos: neck pan, neck tilt and the two grippers.

Half-duplex TTL at 1 Mbps through a USB bus-servo adapter. Packet: FF FF id length instruction params
checksum, where checksum is the inverted low byte of the sum from id to the last parameter. Positions
are 0..4095 counts per turn, little-endian, with 2048 at the servo's centre.
"""

from __future__ import annotations

import itertools
import math
import threading
import time
from dataclasses import dataclass

from lowlevel.serial_port import open_exclusive

try:
    import termios

    _TERMIOS_ERRORS: tuple[type[BaseException], ...] = (termios.error,)
except ImportError:  # non-POSIX platforms without termios
    _TERMIOS_ERRORS = ()

_SERIAL_ERRORS: tuple[type[BaseException], ...] = (OSError, *_TERMIOS_ERRORS)
"""Serial/tty exceptions raised on USB-serial hangup (Linux `tcflush` raises `termios.error`, which is not an OSError,
OPUS-R5-2)."""

WRITE, READ = 0x03, 0x02
ADDR_TORQUE_ENABLE = 40
ADDR_GOAL_POSITION = 42
ADDR_PRESENT_POSITION = 56
ADDR_PRESENT_LOAD = 60
ADDR_ID = 5
"""EEPROM, 1 byte, 0 to 253. Every STS3215 ships with the same id, so each is set alone on the bus (C5)."""
ADDR_MAX_TORQUE = 16
"""EEPROM, 2 bytes, 0.1 % of full torque. Addresses from Feetech's STS memory table, matched by LeRobot's driver."""
ADDR_PROTECTION_CURRENT = 28
"""EEPROM, 2 bytes, 6.5 mA per count."""
ADDR_OVERLOAD_TORQUE = 36
"""EEPROM, 1 byte, % of max torque the servo falls back to once its overload protection trips."""
ADDR_LOCK = 55
"""RAM, 1 byte: 0 allows EEPROM writes, 1 locks them."""
ADDR_TORQUE_LIMIT = 48
"""RAM, 2 bytes, 0.1 % of full torque: the limit the servo works to. It is copied from ADDR_MAX_TORQUE at power-on, so
an EEPROM write alone leaves the old limit working until the servo's power is cycled (Neon review 2026-12-02, C10)."""
GRIPPER_MAX_TORQUE, GRIPPER_PROTECTION_CURRENT, GRIPPER_OVERLOAD_TORQUE = 500, 250, 25
"""What LeRobot writes to the SO-101 gripper so a long squeeze cannot burn it out: 50 % torque, about 1.6 A, 25 %."""
COUNTS_PER_RADIAN = 4096 / (2 * math.pi)
CENTRE = 2048


def packet(servo_id: int, instruction: int, params: bytes) -> bytes:
    body = bytes([servo_id, len(params) + 2, instruction]) + params
    return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])


SPEED_MAX = 0x7FFF
"""The goal speed register's largest value: bit 15 is the sign bit of Feetech's signed registers."""


def goal_packet(servo_id: int, counts: int, speed: int = 0) -> bytes:
    counts = min(max(counts, 0), 4095)
    speed = min(max(speed, 0), SPEED_MAX)  # bytes() raised on a negative or too large speed (M6 minor)
    params = bytes([ADDR_GOAL_POSITION, counts & 0xFF, counts >> 8, 0, 0, speed & 0xFF, speed >> 8])
    return packet(servo_id, WRITE, params)


def read_packet(servo_id: int, address: int, length: int) -> bytes:
    return packet(servo_id, READ, bytes([address, length]))


def parse_status(reply: bytes, length: int, servo_id: int | None = None) -> tuple[int, bytes] | None:
    """(error byte, parameter bytes) of a status packet, or None if it is short, misframed, fails its checksum, or,
    given `servo_id`, comes from another servo."""
    if len(reply) < 6 + length or reply[:2] != b"\xff\xff" or reply[3] != length + 2:
        return None
    if servo_id is not None and reply[2] != servo_id:
        return None
    body = reply[2 : 5 + length]
    if (~sum(body) & 0xFF) != reply[5 + length]:
        return None
    return reply[4], reply[5 : 5 + length]


def parse_reply(reply: bytes, length: int, servo_id: int | None = None) -> bytes | None:
    """Parameter bytes of a status packet, or None as parse_status gives None."""
    status = parse_status(reply, length, servo_id)
    return None if status is None else status[1]


ERROR_BITS = {0: "input voltage", 1: "angle sensor", 2: "overheat", 3: "overcurrent", 5: "overload"}
"""The status packet's error byte (byte 4), from Feetech's STS protocol manual. It was never read (M6). C5 checks
overload by squeezing a gripper on a block (Bench steps)."""


def error_names(error: int) -> str:
    """The error byte as words: 'overload', or 'error bit 4' for a bit the manual does not name."""
    return ", ".join(ERROR_BITS.get(bit, f"error bit {bit}") for bit in range(8) if error & (1 << bit))


def transact(port, data: bytes, length: int, servo_id: int) -> tuple[int, bytes] | None:
    """Send one packet to one servo and read its status reply before anything else goes out. On the half-duplex wire a
    packet sent while a reply is still coming collides with it: the writes' replies went unread, so back-to-back goals
    and torque enables were lost (Neon review 2026-12-02, M6). (error byte, parameters), or None without a clean
    reply."""
    try:
        port.reset_input_buffer()
    except _TERMIOS_ERRORS as error:
        raise OSError(*error.args) from error
    port.write(data)
    return parse_status(port.read(6 + length), length, servo_id)


def read_register(port, servo_id: int, address: int, length: int) -> int | None:
    """A little-endian register value read from one servo, or None if it did not answer cleanly."""
    status = transact(port, read_packet(servo_id, address, length), length, servo_id)
    return None if status is None else int.from_bytes(status[1], "little")


def write_register(
    port, servo_id: int, address: int, value: int, length: int, settle: float = 0.0
) -> int | None:
    """Write one register and wait for the servo's reply. Its error byte, or None without a clean reply."""
    status = transact(
        port, packet(servo_id, WRITE, bytes([address]) + value.to_bytes(length, "little")), 0, servo_id
    )
    if settle:
        time.sleep(settle)
    return None if status is None else status[0]


def find_servos(port, ids=range(254)) -> list[int]:
    """The ids that answer a position read on an open serial port, each reply checked to come from that id."""
    return [
        servo_id for servo_id in ids if read_register(port, servo_id, ADDR_PRESENT_POSITION, 2) is not None
    ]


def set_servo_id(port, new: int, settle: float = 0.02) -> int:
    """Give the one servo on the bus the id `new`, verifying each step. Returns its old id. Refuses unless exactly one
    servo answers, since every servo sharing the old id would take the new one too. Whatever happens, EEPROM is
    relocked at whichever id the servo answers on."""
    if not 0 <= new <= 253:
        raise ValueError(f"servo ids run from 0 to 253, not {new}")
    found = find_servos(port)
    if len(found) != 1:
        raise ValueError(f"connect exactly one servo to the adapter; found {found or 'none'}")
    old = found[0]
    if new != old:
        write_register(port, old, ADDR_LOCK, 0, 1, settle)
        if read_register(port, old, ADDR_LOCK, 1) != 0:
            write_register(port, old, ADDR_LOCK, 1, 1, settle)
            raise ValueError(f"servo {old} did not unlock its EEPROM; nothing was changed")
        write_register(port, old, ADDR_ID, new, 1, settle)
        answering = find_servos(port, [old, new])
        if len(answering) == 1:
            write_register(port, answering[0], ADDR_LOCK, 1, 1, settle)
        if answering != [new]:
            raise ValueError(
                f"the id write did not take: answering on {answering or 'no id'}. Power-cycle the servo and run "
                "servo-scan, then try again"
            )
    elif read_register(port, new, ADDR_LOCK, 1) != 1:
        write_register(port, new, ADDR_LOCK, 1, 1, settle)
    if read_register(port, new, ADDR_LOCK, 1) != 1:
        raise ValueError(
            f"servo {new} has its id but its EEPROM did not relock; run servo-id --to {new} again"
        )
    return old


GRIPPER_LIMITS = (
    (ADDR_MAX_TORQUE, GRIPPER_MAX_TORQUE, 2),
    (ADDR_PROTECTION_CURRENT, GRIPPER_PROTECTION_CURRENT, 2),
    (ADDR_OVERLOAD_TORQUE, GRIPPER_OVERLOAD_TORQUE, 1),
)
"""(address, value, bytes) of each gripper limit kept in EEPROM."""
GRIPPER_WORKING_LIMITS = ((ADDR_TORQUE_LIMIT, GRIPPER_MAX_TORQUE, 2),)
"""(address, value, bytes) of each gripper limit in RAM, written at every open: no EEPROM wear, and right this session
whether or not the servo copies the EEPROM cap at once."""


OPEN_ATTEMPTS = 3
"""Attempts per servo check step at port open so one dropped half-duplex reply never faults a healthy servo."""


def ensure_gripper_limits(port, servo_id: int, settle: float = 0.01, attempts: int = OPEN_ATTEMPTS) -> str | None:
    """Make a gripper's limits match GRIPPER_LIMITS, writing EEPROM only where a value differs so restarts cost no
    EEPROM wear, and leave EEPROM locked; then the working limit in RAM, GRIPPER_WORKING_LIMITS. Returns None when every
    limit reads back right and the lock reads set, otherwise what is wrong.

    Retries each half-duplex register read/write up to `attempts` times so a single dropped reply never faults a healthy
    gripper or needlessly unlocks EEPROM; if any initial EEPROM read still fails after retries, returns unanswered
    without unlocking or writing EEPROM (M6 minor, NEON-R3-4, CARBON-R3-1)."""
    tries = max(1, attempts)

    def read_retry(address: int, size: int) -> int | None:
        for _ in range(tries):
            value = read_register(port, servo_id, address, size)
            if value is not None:
                return value
        return None

    def write_retry(address: int, value: int, size: int) -> bool:
        for _ in range(tries):
            if write_register(port, servo_id, address, value, size, settle) is not None:
                return True
            if read_register(port, servo_id, address, size) == value:
                return True
        return False

    held = [read_retry(a, n) for a, _, n in GRIPPER_LIMITS]
    if all(value is None for value in held):
        return f"servo {servo_id}: did not answer, nothing written"
    missing = [a for (a, _, _), now in zip(GRIPPER_LIMITS, held, strict=True) if now is None]
    if missing:
        return f"servo {servo_id}: address {', '.join(map(str, missing))} did not answer, nothing written"
    wrong = [(a, v, n) for (a, v, n), now in zip(GRIPPER_LIMITS, held, strict=True) if now != v]
    if wrong:
        try:
            write_retry(ADDR_LOCK, 0, 1)
            for address, value, size in wrong:
                write_retry(address, value, size)
        finally:
            write_retry(ADDR_LOCK, 1, 1)
    if read_retry(ADDR_LOCK, 1) != 1:
        write_retry(ADDR_LOCK, 1, 1)
    for address, value, size in GRIPPER_WORKING_LIMITS:
        if read_retry(address, size) != value:
            write_retry(address, value, size)
    problems = [
        f"address {a} did not read back {v}"
        for a, v, n in GRIPPER_LIMITS + GRIPPER_WORKING_LIMITS
        if read_retry(a, n) != v
    ]
    if read_retry(ADDR_LOCK, 1) != 1:
        problems.append("EEPROM did not relock")
    return f"servo {servo_id}: {', '.join(problems)}" if problems else None


@dataclass(frozen=True)
class ServoMount:
    servo_id: int
    direction: float = 1.0
    """+1 if a positive joint angle turns the servo toward higher counts."""
    zero_counts: int = CENTRE
    """Servo reading with the joint at zero. Measured once at assembly and saved in config/robot.yaml."""

    def counts(self, angle: float) -> int:
        raw = self.zero_counts + self.direction * angle * COUNTS_PER_RADIAN
        if not math.isfinite(raw):
            raise ValueError(f"servo angle must produce finite counts, got {angle!r}")
        return round(raw)

    def angle(self, counts: int) -> float:
        return self.direction * (counts - self.zero_counts) / COUNTS_PER_RADIAN


READING_TTL = 0.2
"""Seconds a servo's position reading counts as current. Older, the servo is left out of `angles` until it answers."""
REOPEN_SECONDS = 1.0
"""Wait between attempts to reopen the port after a serial error, as lowlevel.imu.SerialReader waits."""
BUS_DOWN = "servo bus down"
"""The start of every servo's fault while the adapter's port is gone; the serial error follows."""


class ServoBus:
    """The servo bus, run by its own thread so serial traffic never delays the control tick.

    `set_angle` only records a target. The thread writes a target when it changes, then reads one servo's
    position (and, for grippers, its load) per pass, round-robin.
    """

    def __init__(
        self, port: str, mounts: dict[str, ServoMount], period: float = 0.005, eeprom_settle: float = 0.01
    ) -> None:
        self._port = port
        self.mounts = mounts
        self._lock = threading.Lock()
        self._targets: dict[str, float] = {}
        self._sent: dict[str, int] = {}
        self._angles: dict[str, float] = {}
        """Last good position reading per servo. A servo never read is absent, never 0.0: a guessed angle written back
        as a goal would move it."""
        self._read_at: dict[str, float] = {}
        self._loads: dict[str, float] = {}
        self._load_at: dict[str, float] = {}
        self.errors: dict[str, str] = {}
        """Servos whose last reply carried error bits, with their names: overload, overheat and the rest. Reported, not
        acted on: an overloaded gripper must still be able to open. Replaced whole, as faults is (M6)."""
        self._period = period
        self._eeprom_settle = eeprom_settle
        self.faults: dict[str, str] = {}
        """Servos that will not move, with the reason: left with torque off because their limits could not be verified,
        or every servo while the adapter's port is gone (BUS_DOWN). Replaced whole, never edited, so a reader on
        another thread sees one state or the other."""
        self._port_lock = threading.Lock()
        """Held while opening or closing the serial port, so close() and reconnect never race."""
        self._running = True
        self._stopped = threading.Event()
        """Set by close, so a reopen wait ends at once."""
        self._open()
        self._thread = threading.Thread(target=self._run, name="servos", daemon=True)
        self._thread.start()

    def _open(self) -> None:
        """Open the port, check the grippers' limits, switch torque on and take a first reading. At start, and again
        after the adapter came back. A failure part way closes the port, so the next pass fails and opens it again: left
        open, the passes ran on it and every servo stayed BUS_DOWN for good (Neon review 2026-12-02, M6)."""
        with self._port_lock:
            if not self._running:
                return
            self._serial = open_exclusive(self._port, 1_000_000, timeout=0.005)
            try:
                self._check()
            except BaseException:
                self._serial.close()
                raise

    def _disable_torque(self, servo_id: int) -> bool:
        """Switch a faulted servo's torque off and confirm read-back == 0 so 'limp' is truthful (C10, OPUS-R2-6)."""
        for _ in range(OPEN_ATTEMPTS):
            write_register(self._serial, servo_id, ADDR_TORQUE_ENABLE, 0, 1)
            if read_register(self._serial, servo_id, ADDR_TORQUE_ENABLE, 1) == 0:
                return True
        return False

    def _check(self) -> None:
        self.errors = {}  # a servo that stays silent after a reopen kept its old error for good (R4-5)
        with self._lock:
            self._sent.clear()  # a servo power-cycled with the adapter holds no goal: send every target again (M6)
        faults = {}
        for name, mount in self.mounts.items():
            if "gripper" in name:
                problem = ensure_gripper_limits(self._serial, mount.servo_id, self._eeprom_settle)
                if problem is not None:
                    faults[name] = problem
        for name, mount in self.mounts.items():
            if name in faults:  # one left on by an earlier run would stay on at an unverified torque (C10)
                if not self._disable_torque(mount.servo_id):
                    faults[name] += "; its torque did not read back off"
            else:
                enabled = False
                for _ in range(OPEN_ATTEMPTS):
                    error = write_register(self._serial, mount.servo_id, ADDR_TORQUE_ENABLE, 1, 1)
                    if error is not None:
                        self._note(name, error)
                        enabled = True
                        break
                    status = transact(
                        self._serial, read_packet(mount.servo_id, ADDR_TORQUE_ENABLE, 1), 1, mount.servo_id
                    )
                    if status is not None and status[1][0] == 1:
                        self._note(name, status[0])
                        enabled = True
                        break
                if not enabled:
                    faults[name] = f"servo {mount.servo_id}: did not answer torque enable"
                    if not self._disable_torque(mount.servo_id):
                        faults[name] += "; its torque did not read back off"
        for name, mount in self.mounts.items():  # a real reading before anyone can ask for one
            attempts = 1 if name in faults else OPEN_ATTEMPTS
            counts = None
            for _ in range(attempts):
                counts = self._read(name, ADDR_PRESENT_POSITION)
                if counts is not None:
                    break
            if counts is not None:
                with self._lock:
                    self._angles[name] = mount.angle(counts)
                    self._read_at[name] = time.monotonic()
            elif name not in faults:
                faults[name] = f"servo {mount.servo_id}: did not answer initial position read"
                if not self._disable_torque(mount.servo_id):
                    faults[name] += "; its torque did not read back off"
        self.faults = faults

    def set_angle(self, name: str, angle: float) -> None:
        if name not in self.mounts:  # raised in the servo thread, it would end the thread
            raise KeyError(f"no servo named {name!r} on this bus")
        if isinstance(angle, bool) or not isinstance(angle, (int, float)):
            raise ValueError(f"servo {name!r} angle must be a finite number, not {angle!r}")
        try:
            value = float(angle)
        except OverflowError as error:
            raise ValueError(f"servo {name!r} angle must be a finite number, not {angle!r}") from error
        if not math.isfinite(value):
            raise ValueError(f"servo {name!r} angle must be a finite number, not {angle!r}")
        self.mounts[name].counts(value)  # validate finite counts up front so _run never dies on round(nan/inf)
        with self._lock:
            self._targets[name] = value

    def angles(self) -> dict[str, float]:
        """Present angle of each servo read within READING_TTL. Servos without a current reading are left out."""
        now = time.monotonic()
        with self._lock:
            return {name: a for name, a in self._angles.items() if now - self._read_at[name] <= READING_TTL}

    def loads(self) -> dict[str, float]:
        """Present load of each gripper read within READING_TTL, a fraction of stall signed as the joint angle is: tells
        whether a gripper is holding something. A load with no reading behind it was reported for good (M6)."""
        now = time.monotonic()
        with self._lock:
            return {
                name: load for name, load in self._loads.items() if now - self._load_at[name] <= READING_TTL
            }

    def _read(self, name: str, address: int) -> int | None:
        servo_id = self.mounts[name].servo_id
        status = transact(self._serial, read_packet(servo_id, address, 2), 2, servo_id)
        if status is None:
            return None
        self._note(name, status[0])
        return int.from_bytes(status[1], "little")

    def _note(self, name: str, error: int) -> None:
        """Keep the error bits of `name`'s latest reply in errors."""
        if error:
            if self.errors.get(name) != error_names(error):
                self.errors = {**self.errors, name: error_names(error)}
        elif name in self.errors:
            self.errors = {key: value for key, value in self.errors.items() if key != name}

    @property
    def alive(self) -> bool:
        """Whether the background servo bus thread is still running."""
        return self._thread.is_alive()

    def _recover_bus(self, error: BaseException) -> bool:
        """Mark every mount BUS_DOWN and try reopening the port after REOPEN_SECONDS. Returns False if closing."""
        if not self._running:
            return False
        self.faults = dict.fromkeys(
            self.mounts, f"{BUS_DOWN}: {error}. Check the servo adapter's USB cable"
        )
        self.errors = {}  # nothing is known of a servo on a bus that is down (tk1-control-4 R4-5)
        if self._stopped.wait(REOPEN_SECONDS):
            return False  # closed while waiting
        with self._port_lock:
            if not self._running:
                return False
            try:
                self._serial.close()
            except Exception:
                pass  # a port that will not close is still replaced: the open must be tried (R4-5)
        try:
            self._open()
        except _SERIAL_ERRORS:
            pass  # still gone: the next pass fails on the closed port and this runs again
        except Exception:
            pass
        return True

    def _run(self) -> None:
        if not self.mounts:
            return  # nothing to drive: cycle() of nothing raised StopIteration in the thread (M6 minor)
        names = itertools.cycle(self.mounts)
        try:
            while self._running:
                try:
                    self._pass(next(names))
                except _SERIAL_ERRORS as error:  # pyserial SerialException (OSError) or POSIX termios.error on hangup
                    # Until now this ended the thread in silence: readings expired, no fault was reported and set_servos
                    # kept answering ok while nothing moved (Fable R4 R4-SW-8, OPUS-R5-2)
                    if not self._recover_bus(error):
                        return
                    continue
                except Exception as error:
                    # Last-resort guard so no unexpected driver error can end the servo thread in silence (OPUS-R5-2)
                    if not self._recover_bus(error):
                        return
                    continue
                time.sleep(self._period)
        finally:
            if self._running:
                self.faults = dict.fromkeys(self.mounts, f"{BUS_DOWN}: servo thread stopped")
                self.errors = {}

    def _pass(self, name: str) -> None:
        """Write the goals that changed, then read one servo. A faulted servo is sent no goal: on an STS3215 a goal may
        switch torque on, and its limits are unverified (Neon review 2026-12-02, C10)."""
        faults = self.faults
        with self._lock:
            pending = {
                servo: self.mounts[servo].counts(angle)
                for servo, angle in self._targets.items()
                if servo not in faults and self._sent.get(servo) != self.mounts[servo].counts(angle)
            }
        for servo, counts in pending.items():
            servo_id = self.mounts[servo].servo_id
            status = transact(self._serial, goal_packet(servo_id, counts), 0, servo_id)
            if status is not None:  # without its reply the goal may be lost: sent again next pass (M6)
                self._sent[servo] = counts
                self._note(servo, status[0])
        mount = self.mounts[name]
        counts = self._read(name, ADDR_PRESENT_POSITION)
        raw_load = self._read(name, ADDR_PRESENT_LOAD) if "gripper" in name else None
        with self._lock:
            if counts is not None:
                self._angles[name] = mount.angle(counts)
                self._read_at[name] = time.monotonic()
            if raw_load is not None:
                magnitude = (raw_load & 0x3FF) / 1000.0
                load = -magnitude if raw_load & 0x400 else magnitude
                self._loads[name] = mount.direction * load  # signed as the joint angle is (M6 minor)
                self._load_at[name] = time.monotonic()

    def close(self) -> None:
        with self._port_lock:
            self._running = False
        self._stopped.set()
        self._thread.join(timeout=REOPEN_SECONDS + 1.0)
        with self._port_lock:
            self._serial.close()
