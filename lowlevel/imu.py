"""The IMU bridge link: an ESP32-C3 reads the BNO085 and the emergency-stop contact and streams packets over USB.

Packet, little-endian, 34 bytes at 200 Hz:
    AA 55 | sequence u8 | flags u8 | quaternion w x y z f32 | gyro x y z f32 | CRC-16/CCITT-FALSE u16
Flag bit 0 is set while the emergency stop is pressed. Flag bit 1 is set while the RC transmitter is on,
in range and switched to run. Flag bit 2 is set while the dump resistor's thermal cutoff 1 reads open (hot).
The firmware is lowlevel/firmware/imu_bridge.
"""

from __future__ import annotations

import binascii
import math
import struct
import threading
from collections import deque
from dataclasses import dataclass

from lowlevel.safety import LIMITS
from lowlevel.serial_port import open_exclusive

try:
    import termios

    _TERMIOS_ERRORS: tuple[type[BaseException], ...] = (termios.error,)
except ImportError:  # non-POSIX platforms without termios
    _TERMIOS_ERRORS = ()

HEADER = b"\xaa\x55"
BODY = struct.Struct("<BB4f3f")
PACKET_SIZE = len(HEADER) + BODY.size + 2
ESTOP_FLAG = 0x01
RC_RUN_FLAG = 0x02
RESISTOR_HOT_FLAG = 0x04
STAMP_STEP = 1e-4
"""Seconds a packet's stamp is kept after the packet stamped before it, so take_all never runs backward."""


def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE. In C: a Python loop held the interpreter for about 0.15 ms a batch on the N100, on a thread
    the control thread can wait behind (Fable R3 R3-SN-13)."""
    return binascii.crc_hqx(data, 0xFFFF)


@dataclass(frozen=True)
class Packet:
    sequence: int
    estop: bool
    rc_run: bool
    quaternion: tuple[float, float, float, float]
    gyro: tuple[float, float, float]
    resistor_hot: bool = False
    """The dump resistor's thermal cutoff 1 reads open, on its own input (Fable R3 R3-PW-6)."""


def encode(packet: Packet) -> bytes:
    flags = (
        (ESTOP_FLAG if packet.estop else 0)
        | (RC_RUN_FLAG if packet.rc_run else 0)
        | (RESISTOR_HOT_FLAG if packet.resistor_hot else 0)
    )
    body = BODY.pack(packet.sequence & 0xFF, flags, *packet.quaternion, *packet.gyro)
    return HEADER + body + struct.pack("<H", crc16(body))


NORM_SLACK = 0.05
"""A packet's quaternion is dropped when its squared norm is further than this from 1. The BNO085 sends unit
quaternions in 32-bit floats, far inside it."""


class Parser:
    """Feed it bytes as they arrive. It resynchronizes on the header and drops packets whose CRC fails, and packets
    whose readings are not numbers or whose quaternion is not a rotation."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.dropped = 0

    def reset(self) -> None:
        """Forget a partial packet: after the port reopens, those bytes belong to no packet that will finish."""
        self._buffer.clear()

    def feed(self, data: bytes) -> list[Packet]:
        self._buffer.extend(data)
        packets = []
        while True:
            start = self._buffer.find(HEADER)
            if start < 0:
                del self._buffer[: max(0, len(self._buffer) - 1)]
                return packets
            del self._buffer[:start]
            if len(self._buffer) < PACKET_SIZE:
                return packets
            body = bytes(self._buffer[2 : 2 + BODY.size])
            (crc,) = struct.unpack_from("<H", self._buffer, 2 + BODY.size)
            if crc != crc16(body):
                self.dropped += 1
                del self._buffer[:2]
                continue
            sequence, flags, w, x, y, z, gx, gy, gz = BODY.unpack(body)
            if not all(math.isfinite(v) for v in (w, x, y, z, gx, gy, gz)) or abs(w * w + x * x + y * y + z * z - 1.0) > NORM_SLACK:
                # A valid CRC over a NaN or over a quaternion that is no rotation: the sensor's own fault, never pass it
                # on. (0, 0, 0, 0) rotated gravity to straight down and read perfectly level (Neon review 2026-12-02, M8)
                self.dropped += 1
                del self._buffer[:PACKET_SIZE]
                continue
            estop, rc_run = bool(flags & ESTOP_FLAG), bool(flags & RC_RUN_FLAG)
            hot = bool(flags & RESISTOR_HOT_FLAG)
            packets.append(Packet(sequence, estop, rc_run, (w, x, y, z), (gx, gy, gz), resistor_hot=hot))
            del self._buffer[:PACKET_SIZE]


def rotate(
    quaternion: tuple[float, float, float, float], mount: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """World-from-base orientation, given world-from-sensor and the sensor's fixed pose in the base (base-from-sensor)."""
    w1, x1, y1, z1 = quaternion
    w2, x2, y2, z2 = (mount[0], -mount[1], -mount[2], -mount[3])
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def rotate_vector(
    mount: tuple[float, float, float, float], vector: tuple[float, float, float]
) -> tuple[float, float, float]:
    """A sensor-frame vector expressed in the base frame."""
    w, x, y, z = mount
    vx, vy, vz = vector
    cx, cy, cz = (y * vz - z * vy, z * vx - x * vz, x * vy - y * vx)
    ccx, ccy, ccz = (y * cz - z * cy, z * cx - x * cz, x * cy - y * cx)
    return (vx + 2 * (w * cx + ccx), vy + 2 * (w * cy + ccy), vz + 2 * (w * cz + ccz))


def tilt(pitch: float, roll: float) -> tuple[float, float, float, float]:
    """Pitch about y (nose down positive), then roll about x, in degrees, as a w x y z rotation: Ry(pitch) Rx(roll)."""
    p, r = math.radians(pitch) / 2.0, math.radians(roll) / 2.0
    return (math.cos(p) * math.cos(r), math.cos(p) * math.sin(r), math.sin(p) * math.cos(r), -math.sin(p) * math.sin(r))


def trimmed(mount: tuple[float, float, float, float], trim: tuple[float, float]) -> tuple[float, float, float, float]:
    """`mount` with the level trim composed in: tilt(trim) x mount, so a torso set level reads level (TKS-6)."""
    w, x, y, z = mount
    return rotate(tilt(*trim), (w, -x, -y, -z))  # rotate(a, b) is a x conj(b)


def level_trim(gravity: tuple[float, float, float], trim: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
    """The imu_trim, pitch and roll in degrees, that makes `gravity` read level: `gravity` is the mean base-frame
    reading with the torso set level, taken with `trim` already in the mount (review 2026-12-01, TKS-6)."""
    w, x, y, z = tilt(*trim)
    gx, gy, gz = rotate_vector((w, -x, -y, -z), gravity)  # back to what the board reads before any trim
    norm = math.sqrt(gx * gx + gy * gy + gz * gz)
    if norm == 0.0:
        raise ValueError("a gravity reading of zero has no direction to level")
    return math.degrees(math.asin(max(-1.0, min(1.0, gx / norm)))), math.degrees(math.atan2(-gy, -gz))


QUIET = 0.1
"""Seconds without a packet before the bridge counts as silent."""
RATE_WINDOW = 1.0
"""Seconds of arrivals the packet rate is counted over."""
PACKET_PERIOD = 0.005
"""Seconds between the bridge's packets: REPORT_US in imu_bridge.ino, 200 Hz. Packets that arrive together in one read
are stamped back from the newest by this much each (Fable R1 S7)."""
SERIAL_TIMEOUT = 0.002
"""The serial read timeout, on the first open and on every reopen. With read(max(1, in_waiting)) a packet is handed on
within about this long of its last byte; the old 20 ms timeout and read(256) delivered the IMU in 20 ms batches that
training never saw (Fable R1 S7)."""
QUEUE_DEPTH = 64
"""Stamped packets kept for take_all, about 0.3 s at 200 Hz. Older ones are dropped if nobody takes them."""


class LinkStats:
    """How the bridge's packets are arriving: `take` hands the control loop only the newest packet of each read, so
    without these a bridge delivering 120 packets a second looks healthy until a 50 ms gap trips "no IMU data"."""

    def __init__(self) -> None:
        self.packets = 0
        """Good packets since start."""
        self.gaps = 0
        """Sequence numbers that never arrived: lost, or dropped for a bad CRC."""
        self.max_arrival_gap = 0.0
        """The longest time between two reads that completed a packet, seconds, since start. The rate is a count
        over a second and the stamps put a burst's packets a period apart, so neither shows a stall followed by its
        backlog; this does (Fable R4 R4-SN-4). The wait while a port is reopened is not counted: reopens are."""
        self._last: int | None = None
        self._arrived: float | None = None
        self._arrivals: deque[tuple[float, int]] = deque()

    def note(self, now: float, packets: list[Packet]) -> None:
        """Count one read's good packets. The sequence is one byte and wraps."""
        for packet in packets:
            if self._last is not None:
                self.gaps += (packet.sequence - self._last - 1) & 0xFF
            self._last = packet.sequence
        self.packets += len(packets)
        if self._arrived is not None:
            self.max_arrival_gap = max(self.max_arrival_gap, now - self._arrived)
        self._arrived = now
        self._arrivals.append((now, len(packets)))
        self._trim(now)

    def restart(self) -> None:
        """The port was reopened: the bridge may have reset, so the next packet counts no gap."""
        self._last = None
        self._arrived = None

    def rate(self, now: float) -> float:
        """Packets per second over the last RATE_WINDOW seconds. Low for the first second after start."""
        self._trim(now)
        return sum(count for _, count in self._arrivals) / RATE_WINDOW

    def _trim(self, now: float) -> None:
        while self._arrivals and now - self._arrivals[0][0] >= RATE_WINDOW:
            self._arrivals.popleft()
REOPEN_SECONDS = 1.0
"""Wait between attempts to reopen the port after a serial error."""


def _flush(port) -> None:
    """Drop what the tty buffered before the port opened: packets from before an open are not news (Neon re-check
    2026-12-02, tk1-control-1 F1). Best effort: the USB layer may still hand over a few, which is why
    sysid.bench.bridge_released also wants the release to last."""
    import serial

    try:
        port.reset_input_buffer()
    except (AttributeError, serial.SerialException, OSError, *_TERMIOS_ERRORS):
        pass


class SerialReader:
    """Background reader of the bridge's serial port. `latest` is the newest good packet and when it arrived."""

    def __init__(self, port: str, clock) -> None:
        self._port = port
        self._serial = open_exclusive(port, 921600, timeout=SERIAL_TIMEOUT)
        _flush(self._serial)
        self.reopens = 0
        """Serial errors survived by reopening the port."""
        self._clock = clock
        self._parser = Parser()
        self._stats = LinkStats()
        self._lock = threading.Lock()
        self._latest: tuple[float, Packet] | None = None
        """The newest good packet and its stamp: what alive and estop read."""
        self._hot_run = 0
        """Packets in a row, up to the newest, whose cutoff 1 flag was set."""
        self._cool_seen = False
        """A packet with cutoff 1 closed has arrived since the port opened. Until one has, the count proves nothing and
        an open packet reads hot (Neon review 2026-12-02, C6)."""
        self._queue: deque[tuple[float, Packet]] = deque(maxlen=QUEUE_DEPTH)
        """Stamped packets not yet taken, oldest first."""
        self._running = True
        self._stopped = threading.Event()
        """Set by close, so a reopen wait ends at once."""
        self._port_lock = threading.Lock()
        """Held while reopening or closing the port, so close() and a reopen can never interleave."""
        self._thread = threading.Thread(target=self._run, name="imu", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import serial

        while self._running:
            try:
                # A failed _reopen leaves the closed port; pyserial 3.5's in_waiting calls fcntl.ioctl(None) without
                # checking is_open and raises TypeError, which would kill the reader thread (Deep W2 A1).
                if not getattr(self._serial, "is_open", True):
                    raise serial.SerialException("port closed: reopening")
                # what is waiting, or one byte under the short timeout: never block for a fixed count (Fable R1 S7).
                # in_waiting is inside the try: an unplugged port raises there too
                data = self._serial.read(max(1, self._serial.in_waiting))
            except (serial.SerialException, OSError, *_TERMIOS_ERRORS):
                # unplugged or reset: the bridge reads as silent, so the robot damps, until the port opens again
                if self._stopped.wait(REOPEN_SECONDS):
                    return  # closed while waiting
                self._reopen()
                continue
            packets = self._parser.feed(data) if data else []
            if packets:
                with self._lock:
                    now = self._clock()
                    if self._latest is not None and now - self._latest[0] > QUIET:
                        # the bridge was silent, perhaps rebooted: what it says now is as fresh as after a reopen
                        # (Neon re-check 2026-12-02, tk1-control-1 F1)
                        self._hot_run = 0
                        self._cool_seen = False
                    self._stats.note(now, packets)
                    # the newest arrived now; the bridge sent each earlier one a packet period before the next
                    # never before the packet stamped last: a burst that follows a read by less than its own span
                    # would stamp its first packets before that read's, and take_all would run backward (GE-DRI-1)
                    floor = self._latest[0] if self._latest is not None else -math.inf
                    last = len(packets) - 1
                    for index, packet in enumerate(packets):
                        stamp = max(now - (last - index) * PACKET_PERIOD, min(now, floor + STAMP_STEP))
                        self._queue.append((stamp, packet))
                        floor = stamp
                        self._hot_run = self._hot_run + 1 if packet.resistor_hot else 0
                        self._cool_seen = self._cool_seen or not packet.resistor_hot
                    self._latest = self._queue[-1]

    def report(self) -> dict:
        """Packet rate over the last second, sequence gaps, packets dropped for a bad CRC or a non-finite value,
        serial errors survived, and the longest gap between arrivals since start, for status. The bridge sends 200
        packets a second, so an arrival gap near the supervisor's imu_timeout is a stall that almost damped the
        robot."""
        with self._lock:
            return {
                "imu_hz": round(self._stats.rate(self._clock()), 1),
                "imu_gaps": self._stats.gaps,
                "imu_crc_drops": self._parser.dropped,
                "imu_reopens": self.reopens,
                "imu_arrival_gap_max_ms": round(self._stats.max_arrival_gap * 1000.0, 1),
            }

    def take(self) -> tuple[float, Packet] | None:
        """The newest stamped packet if one arrived since the last take or take_all, and None otherwise. Older untaken
        packets are dropped."""
        with self._lock:
            if not self._queue:
                return None
            newest = self._queue[-1]
            self._queue.clear()
            return newest

    def take_all(self) -> list[tuple[float, Packet]]:
        """Every stamped packet since the last take or take_all, oldest first (at most QUEUE_DEPTH), for packet-interval
        logging (Fable R1 S7)."""
        with self._lock:
            taken = list(self._queue)
            self._queue.clear()
            return taken

    def _reopen(self) -> None:
        import serial

        with self._port_lock:
            if not self._running:
                return  # close() won: never open the port after it
            try:
                self._serial.close()
            except (serial.SerialException, OSError, *_TERMIOS_ERRORS):
                pass
            try:
                self._serial = open_exclusive(self._port, 921600, timeout=SERIAL_TIMEOUT)
            except (serial.SerialException, OSError, *_TERMIOS_ERRORS):
                return  # still gone: the closed port fails the is_open check next pass and this runs again
            _flush(self._serial)
            with self._lock:
                self.reopens += 1  # only a reopen that worked is an error survived (GE-DRI-3)
                self._parser.reset()
                self._stats.restart()
                self._hot_run = 0
                self._cool_seen = False

    def alive(self) -> bool:
        """True while packets keep arriving. A silent bridge proves nothing about the stop circuit."""
        with self._lock:
            return self._latest is not None and self._clock() - self._latest[0] <= QUIET

    def estop(self) -> bool:
        """True when the button is pressed, the RC transmitter is not saying run, or the bridge has gone quiet.
        Quiet counts as pressed so the robot damps; `alive` tells the two apart."""
        with self._lock:
            if self._latest is None or self._clock() - self._latest[0] > QUIET:
                return True
            packet = self._latest[1]
            return packet.estop or not packet.rc_run

    def resistor_hot(self) -> bool:
        """True once LIMITS.resistor_hot_packets fresh packets in a row have said the dump resistor's cutoff 1 is open:
        every packet is counted here, where none is skipped, and one that says closed starts the count again (Fable R4
        R4-PW-2). A quiet bridge reads False: it is named as silent instead, and `estop` already damps the robot for
        it (Fable R3 R3-PW-6).

        The count filters noise only once a closed packet has been seen since the port opened or reopened: before
        that, the newest packet's flag is the reading, so a fresh reader cannot call an open cutoff cool for 45 ms and
        let power-clear switch motor power on into a hot resistor. The bridge holds packets until three debounced
        samples are taken (10 ms), so packet 0 carries the real contact state (Neon review 2026-12-02, C6;
        CARBON-R2-1)."""
        with self._lock:
            if self._latest is None or self._clock() - self._latest[0] > QUIET:
                return False
            if not self._cool_seen:
                return self._latest[1].resistor_hot
            return self._hot_run >= LIMITS.resistor_hot_packets

    def close(self) -> None:
        with self._port_lock:
            self._running = False
        self._stopped.set()
        self._thread.join(timeout=REOPEN_SECONDS + 1.0)
        with self._port_lock:
            self._serial.close()
