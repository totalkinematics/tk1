"""The physical robot behind the Hardware interface: four SocketCAN buses, the IMU bridge, the servo bus."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from lowlevel import powerboard
from lowlevel.bus import Bus, SocketCanBus, claim_actuators, release_actuators
from lowlevel.feetech import ServoBus, ServoMount
from lowlevel.hardware import BatteryReading, ImuSample, MotorPowerReading
from lowlevel.imu import SerialReader, rotate, rotate_vector
from lowlevel.robot import detect_body
from lowlevel.safety import LIMITS
from spec.robot import BODIES, LIMBS, SERVO_JOINTS, Body

CONFIG = Path(__file__).resolve().parent.parent / "config" / "robot.yaml"


class ConfigError(ValueError):
    """config/robot.yaml says something the robot cannot run with. The message names the file and the setting."""


@dataclass(frozen=True)
class RealConfig:
    can_channels: dict[int, str] = field(
        default_factory=lambda: {bus: f"can{bus - 1}" for bus, _ in LIMBS.values()}
    )
    imu_port: str = "/dev/tk1-imu"
    servo_port: str = "/dev/tk1-servos"
    power_channel: str = "can4"
    power_source: powerboard.PowerSource = powerboard.PowerSource.PACK
    """pack, or bench while tethered to the bench supply. Sets the power board's regen clamp."""
    lower: str | None = None
    """The lower module this robot should have: legs, wheels or stand. None accepts whichever answers."""
    imu_mount: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    """Sensor orientation in the base frame, w x y z. Identity when the board's X points forward and Z up."""
    servos: dict[str, ServoMount] = field(
        default_factory=lambda: {s.name: ServoMount(s.servo_id) for s in SERVO_JOINTS}
    )

    @staticmethod
    def load(path: Path = CONFIG) -> RealConfig:
        """Read `path`, refusing anything it does not know: a misspelt setting would otherwise fall back to a default."""
        if not path.exists():
            return RealConfig()
        raw = yaml.safe_load(path.read_text()) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: expected settings as `key: value` lines")
        known = {f.name for f in fields(RealConfig)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ConfigError(
                f"{path}: unknown setting {', '.join(unknown)}. Known settings: {', '.join(sorted(known))}"
            )
        defaults = RealConfig()
        servos = dict(defaults.servos)
        for name, entry in (raw.get("servos") or {}).items():
            if name not in servos:
                raise ConfigError(
                    f"{path}: servos.{name} is not a servo joint. Servo joints: {', '.join(sorted(servos))}"
                )
            entry = entry or {}
            extra = sorted(set(entry) - {"direction", "zero_counts"})
            if extra:
                raise ConfigError(
                    f"{path}: servos.{name} has unknown setting {', '.join(extra)}. Use direction and zero_counts"
                )
            servos[name] = ServoMount(
                servos[name].servo_id, float(entry.get("direction", 1.0)), int(entry.get("zero_counts", 2048))
            )
        source = raw.get("power_source", defaults.power_source.value)
        try:
            power_source = powerboard.PowerSource(source)
        except ValueError:
            raise ConfigError(
                f"{path}: power_source is {source!r}. Use pack, or bench while tethered"
            ) from None
        lower = raw.get("lower")
        if lower is not None and lower not in BODIES:
            raise ConfigError(f"{path}: lower is {lower!r}. Use {', '.join(sorted(BODIES))}, or leave it out")
        return RealConfig(
            can_channels={
                int(k): str(v) for k, v in (raw.get("can_channels") or defaults.can_channels).items()
            },
            power_channel=str(raw.get("power_channel", defaults.power_channel)),
            power_source=power_source,
            lower=lower,
            imu_port=str(raw.get("imu_port", defaults.imu_port)),
            servo_port=str(raw.get("servo_port", defaults.servo_port)),
            imu_mount=tuple(raw.get("imu_mount", defaults.imu_mount)),
            servos=servos,
        )


class RealHardware:
    def __init__(self, config: RealConfig | None = None) -> None:
        self._lock = claim_actuators()  # before any CAN socket: nothing may touch a running robot's actuators (SW7)
        try:
            self._open(config)
        except BaseException:
            release_actuators(self._lock)
            raise

    def _open(self, config: RealConfig | None) -> None:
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
        powerboard.configure(self._power, self.config.power_source, time.monotonic, time.sleep)
        self._board = powerboard.Monitor(
            self._power, self.config.power_source, time.monotonic, LIMITS.battery_timeout
        )
        self._imu = SerialReader(self.config.imu_port, time.monotonic)
        self._servos = ServoBus(self.config.servo_port, self.config.servos)

    def now(self) -> float:
        return time.monotonic()

    def sleep_until(self, until: float) -> None:
        remaining = until - time.monotonic()
        if remaining > 0.0:
            time.sleep(remaining)

    def pace(self, until: float) -> None:
        self.sleep_until(until)

    def read_imu(self) -> ImuSample | None:
        taken = self._imu.take()
        if taken is None:
            return None
        arrived, packet = taken
        mount = self.config.imu_mount
        return ImuSample(arrived, rotate(packet.quaternion, mount), rotate_vector(mount, packet.gyro))

    def estop_pressed(self) -> bool:
        return self._imu.estop()

    def bridge_alive(self) -> bool:
        return self._imu.alive()

    def battery(self) -> BatteryReading | None:
        report = self._board.poll()
        return None if report is None else BatteryReading(report.status.battery_voltage, report.time)

    def motor_power(self) -> MotorPowerReading | None:
        report = self._board.poll()
        return None if report is None else MotorPowerReading(report.status.motor_power_on, report.time)

    def cut_motor_power(self) -> None:
        self._power.send(powerboard.control(motor_power=False))

    def board_report(self) -> dict:
        """The power board's own fault names, how often it was set up again after a silence, and any setup error."""
        report = self._board.latest
        return {
            "faults": [] if report is None else list(report.status.faults),
            "restarts": self._board.restarts,
            "setup_error": self._board.setup_error,
        }

    def set_servo(self, name: str, angle: float) -> None:
        self._servos.set_angle(name, angle)

    def servo_angles(self) -> dict[str, float]:
        return self._servos.angles()

    def servo_faults(self) -> dict[str, str]:
        return dict(self._servos.faults)

    def close(self) -> None:
        try:
            for bus in self.buses.values():
                bus.close()
            self._power.close()
            self._imu.close()
            self._servos.close()
        finally:
            release_actuators(self._lock)  # even if a close raised (RL-2)
