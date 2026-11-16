"""Feetech STS3215 bus servos: neck pan, neck tilt and the two grippers.

Half-duplex TTL at 1 Mbps through a USB bus-servo adapter. Packet: FF FF id length instruction params
checksum, where checksum is the inverted low byte of the sum from id to the last parameter. Positions
are 0..4095 counts per turn, little-endian, with 2048 at the servo's centre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

WRITE, READ = 0x03, 0x02
ADDR_TORQUE_ENABLE = 40
ADDR_GOAL_POSITION = 42
ADDR_PRESENT_POSITION = 56
ADDR_PRESENT_LOAD = 60
COUNTS_PER_RADIAN = 4096 / (2 * math.pi)
CENTRE = 2048


def packet(servo_id: int, instruction: int, params: bytes) -> bytes:
    body = bytes([servo_id, len(params) + 2, instruction]) + params
    return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])


def goal_packet(servo_id: int, counts: int, speed: int = 0) -> bytes:
    counts = min(max(counts, 0), 4095)
    params = bytes([ADDR_GOAL_POSITION, counts & 0xFF, counts >> 8, 0, 0, speed & 0xFF, speed >> 8])
    return packet(servo_id, WRITE, params)


def read_packet(servo_id: int, address: int, length: int) -> bytes:
    return packet(servo_id, READ, bytes([address, length]))


def parse_reply(reply: bytes, length: int) -> bytes | None:
    """Parameter bytes of a status packet, or None if it is short, misframed or fails its checksum."""
    if len(reply) < 6 + length or reply[:2] != b"\xff\xff" or reply[3] != length + 2:
        return None
    body = reply[2 : 5 + length]
    if (~sum(body) & 0xFF) != reply[5 + length]:
        return None
    return reply[5 : 5 + length]


@dataclass(frozen=True)
class ServoMount:
    servo_id: int
    direction: float = 1.0
    """+1 if a positive joint angle turns the servo toward higher counts."""
    zero_counts: int = CENTRE
    """Servo reading with the joint at zero. Measured once at assembly and saved in config/robot.yaml."""

    def counts(self, angle: float) -> int:
        return round(self.zero_counts + self.direction * angle * COUNTS_PER_RADIAN)

    def angle(self, counts: int) -> float:
        return self.direction * (counts - self.zero_counts) / COUNTS_PER_RADIAN


class ServoBus:
    def __init__(self, port: str, mounts: dict[str, ServoMount]) -> None:
        import serial

        self._serial = serial.Serial(port, 1_000_000, timeout=0.01)
        self.mounts = mounts
        self._angles = {name: 0.0 for name in mounts}
        for mount in mounts.values():
            self._serial.write(packet(mount.servo_id, WRITE, bytes([ADDR_TORQUE_ENABLE, 1])))

    def set_angle(self, name: str, angle: float) -> None:
        self._serial.write(goal_packet(self.mounts[name].servo_id, self.mounts[name].counts(angle)))

    def _read(self, servo_id: int, address: int) -> int | None:
        self._serial.reset_input_buffer()
        self._serial.write(read_packet(servo_id, address, 2))
        data = parse_reply(self._serial.read(8), 2)
        return None if data is None else data[0] | (data[1] << 8)

    def refresh(self, name: str) -> None:
        """Read one servo's position. Call for one servo per control tick so the bus never stalls the loop."""
        counts = self._read(self.mounts[name].servo_id, ADDR_PRESENT_POSITION)
        if counts is not None:
            self._angles[name] = self.mounts[name].angle(counts)

    def load(self, name: str) -> float | None:
        """Present load as a fraction of stall, signed. Tells whether a gripper is holding something."""
        raw = self._read(self.mounts[name].servo_id, ADDR_PRESENT_LOAD)
        if raw is None:
            return None
        magnitude = (raw & 0x3FF) / 1000.0
        return -magnitude if raw & 0x400 else magnitude

    def angles(self) -> dict[str, float]:
        return dict(self._angles)

    def close(self) -> None:
        self._serial.close()
