"""The physical robot behind the Hardware interface: four SocketCAN buses, the IMU bridge, the servo bus."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from lowlevel import powerboard
from lowlevel.bus import Bus, SocketCanBus
from lowlevel.feetech import ServoBus, ServoMount
from lowlevel.hardware import ImuSample
from lowlevel.imu import SerialReader, rotate, rotate_vector
from lowlevel.robot import detect_body
from spec.robot import BODIES, LIMBS, SERVO_JOINTS, Body

CONFIG = Path(__file__).resolve().parent.parent / "config" / "robot.yaml"


@dataclass(frozen=True)
class RealConfig:
    can_channels: dict[int, str] = field(
        default_factory=lambda: {bus: f"can{bus - 1}" for bus, _ in LIMBS.values()}
    )
    imu_port: str = "/dev/tk1-imu"
    servo_port: str = "/dev/tk1-servos"
    power_channel: str = "can4"
    lower: str | None = None
    """The lower module this robot should have: legs, wheels or stand. None accepts whichever answers."""
    imu_mount: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    """Sensor orientation in the base frame, w x y z. Identity when the board's X points forward and Z up."""
    servos: dict[str, ServoMount] = field(
        default_factory=lambda: {s.name: ServoMount(s.servo_id) for s in SERVO_JOINTS}
    )

    @staticmethod
    def load(path: Path = CONFIG) -> RealConfig:
        if not path.exists():
            return RealConfig()
        raw = yaml.safe_load(path.read_text()) or {}
        defaults = RealConfig()
        servos = dict(defaults.servos)
        for name, entry in (raw.get("servos") or {}).items():
            servos[name] = ServoMount(
                servos[name].servo_id, float(entry.get("direction", 1.0)), int(entry.get("zero_counts", 2048))
            )
        return RealConfig(
            can_channels={
                int(k): str(v) for k, v in (raw.get("can_channels") or defaults.can_channels).items()
            },
            power_channel=str(raw.get("power_channel", defaults.power_channel)),
            lower=raw.get("lower"),
            imu_port=str(raw.get("imu_port", defaults.imu_port)),
            servo_port=str(raw.get("servo_port", defaults.servo_port)),
            imu_mount=tuple(raw.get("imu_mount", defaults.imu_mount)),
            servos=servos,
        )


class RealHardware:
    def __init__(self, config: RealConfig | None = None) -> None:
        self.config = config or RealConfig.load()
        self.buses: dict[int, Bus] = {
            bus: SocketCanBus(channel) for bus, channel in self.config.can_channels.items()
        }
        self.body: Body = detect_body(self.buses)
        expected = self.config.lower
        if expected is not None and BODIES[expected] != self.body:
            raise RuntimeError(
                f"config/robot.yaml expects the {expected} module, but the {self.body.lower} module answers"
            )
        self._power = SocketCanBus(self.config.power_channel)
        for frame in powerboard.setup_frames():
            self._power.send(frame)
        self._battery: float | None = None
        self._imu = SerialReader(self.config.imu_port, time.monotonic)
        self._servos = ServoBus(self.config.servo_port, self.config.servos)

    def now(self) -> float:
        return time.monotonic()

    def sleep_until(self, until: float) -> None:
        remaining = until - time.monotonic()
        if remaining > 0.0:
            time.sleep(remaining)

    def read_imu(self) -> ImuSample | None:
        taken = self._imu.take()
        if taken is None:
            return None
        arrived, packet = taken
        mount = self.config.imu_mount
        return ImuSample(arrived, rotate(packet.quaternion, mount), rotate_vector(mount, packet.gyro))

    def estop_pressed(self) -> bool:
        return self._imu.estop()

    def battery_voltage(self) -> float | None:
        for frame in self._power.receive():
            status = powerboard.parse_status(frame)
            if status is not None:
                self._battery = status.battery_voltage
        return self._battery

    def set_servo(self, name: str, angle: float) -> None:
        self._servos.set_angle(name, angle)

    def servo_angles(self) -> dict[str, float]:
        return self._servos.angles()

    def close(self) -> None:
        for bus in self.buses.values():
            bus.close()
        self._power.close()
        self._imu.close()
        self._servos.close()
