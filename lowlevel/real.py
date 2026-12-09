"""The physical robot behind the Hardware interface: four SocketCAN buses, the IMU bridge, the servo bus."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack, closing
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from lowlevel import powerboard
from lowlevel.bus import Bus, BusError, SocketCanBus, claim_actuators, release_actuators
from lowlevel.feetech import ServoBus, ServoMount
from lowlevel.hardware import BatteryReading, ImuSample, MotorPowerReading
from lowlevel.imu import SerialReader, rotate, rotate_vector, trimmed
from lowlevel.robot import detect_body, scan
from lowlevel.safety import LIMITS
from spec.robot import BODIES, LEGS, LIMBS, SERVO_JOINTS, STAND, Body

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
    """Sensor orientation in the base frame, w x y z. Identity when the board's X points forward and Z up. `load`
    composes imu_trim into it."""
    imu_trim: tuple[float, float] = (0.0, 0.0)
    """Degrees of pitch (nose down positive) and roll the IMU reads with the torso set level: the board's error in its
    carrier, measured at C6 with `lowlevel.client level-imu`. A first stand on legs falls with 4 degrees of it
    (review 2026-12-01, TKS-6)."""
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
            direction, zero = entry.get("direction", 1.0), entry.get("zero_counts", 2048)
            # 0 or 2 scaled every goal into the hard stop, and a count past the encoder's 0..4095 was taken as given
            # (Neon review 2026-12-02, minor)
            if isinstance(direction, bool) or direction not in (1, -1):
                raise ConfigError(f"{path}: servos.{name}.direction is {direction!r}. Use 1 or -1")
            if isinstance(zero, bool) or not isinstance(zero, int) or not 0 <= zero <= 4095:
                raise ConfigError(f"{path}: servos.{name}.zero_counts is {zero!r}. Use a whole count from 0 to 4095")
            servos[name] = ServoMount(servos[name].servo_id, float(direction), zero)
        source = raw.get("power_source", defaults.power_source.value)
        try:
            power_source = powerboard.PowerSource(source)
        except ValueError:
            raise ConfigError(
                f"{path}: power_source is {source!r}. Use pack, or bench while tethered"
            ) from None
        trim = raw.get("imu_trim", defaults.imu_trim)
        if (
            not isinstance(trim, (list, tuple))
            or len(trim) != 2
            # bool is an int to Python: [true, false] was taken as 1 and 0 degrees (Neon review 2026-12-02, minor)
            or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) <= LIMITS.imu_trim_max for v in trim
            )
        ):
            raise ConfigError(
                f"{path}: imu_trim is {trim!r}. Give [pitch, roll] in degrees, each within {LIMITS.imu_trim_max:g}: "
                "more means the board is not seated in its carrier T07. Reseat it and run level-imu again"
            )
        trim = (float(trim[0]), float(trim[1]))
        lower = raw.get("lower")
        if lower is not None and lower not in BODIES:
            raise ConfigError(f"{path}: lower is {lower!r}. Use {', '.join(sorted(BODIES))}, or leave it out")
        # One bus named alone left the others out, so their joints had no bus: the rest keep their defaults
        # (Neon review 2026-12-02, minor)
        channels = dict(defaults.can_channels)
        for key, channel in (raw.get("can_channels") or {}).items():
            bus = int(key) if isinstance(key, (int, str)) and str(key).isdigit() else None
            if bus not in channels:
                raise ConfigError(f"{path}: can_channels has bus {key!r}. Buses are {', '.join(map(str, channels))}")
            channels[bus] = str(channel)
        mount = raw.get("imu_mount", defaults.imu_mount)
        if (
            not isinstance(mount, (list, tuple))
            or len(mount) != 4
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in mount)
            or abs(math.hypot(*mount) - 1.0) > 0.01
        ):
            raise ConfigError(f"{path}: imu_mount is {mount!r}. Give the mount's quaternion [w, x, y, z], of norm 1")
        return RealConfig(
            can_channels=channels,
            power_channel=str(raw.get("power_channel", defaults.power_channel)),
            power_source=power_source,
            lower=lower,
            imu_port=str(raw.get("imu_port", defaults.imu_port)),
            servo_port=str(raw.get("servo_port", defaults.servo_port)),
            imu_mount=trimmed(tuple(float(v) for v in mount), trim),
            imu_trim=trim,
            servos=servos,
        )


class BodyUnknown(RuntimeError):
    """Nothing can say which lower module is fitted: no actuator can answer and config/robot.yaml does not name it."""


def choose_body(
    buses: Mapping[int, Bus],
    expected: str | None,
    motor_power: bool | None,
    sleep: Callable[[float], None] = time.sleep,
    power_channel: str = "can4",
) -> Body:
    """The body to run: the lower module that answers, checked against `expected` (config/robot.yaml's `lower`).

    `motor_power` is the power board's report, None if it gave none. The scan is skipped where nobody can answer it,
    because frames nobody acknowledges stay in the interface's 10-frame transmit queue from one daemon start to the
    next until it refuses them all (Fable R3 R3-SW-1): on the stand, where nothing is wired to the leg buses, and
    with motor power off. Then the config names the module, and without it the daemon refuses to guess: unpowered
    legs would otherwise read as the stand and never be enabled. On the stand with motor power on, one GET_ID goes to
    one leg actuator per leg bus, two frames that fit that queue, and an answer refuses the start: fitted, powered legs
    would otherwise hang limp and unreported (review 2026-12-01, TKC-10).
    """
    if expected == STAND.lower:
        # Unless motor power is known to be off: with no status from the board, powered legs went unasked and hung
        # limp (Neon review 2026-12-02, M7). Unpowered, nothing can answer and the frames would only fill the queue
        if motor_power is not False:
            fitted = _legs_answering(buses, sleep)
            if fitted:
                raise RuntimeError(
                    f"config/robot.yaml says lower: stand, but the legs answer ({', '.join(fitted)}). Set lower: legs "
                    "(docs/build.md section 6), or switch motor power off and unplug the leg trunks"
                )
        return STAND
    if motor_power is False and expected is not None:
        return BODIES[expected]
    found = None if motor_power is False else detect_body(buses, sleep)
    if found is not None and found != STAND:
        if expected is not None and BODIES[expected] != found:
            raise RuntimeError(f"config/robot.yaml expects the {expected} module, but the {found.lower} module answers")
        return found
    if expected is not None:
        raise RuntimeError(f"config/robot.yaml expects the {expected} module, but the stand module answers")
    if motor_power is True:
        return STAND
    why = "motor power is off" if motor_power is False else "the power board gave no status"
    raise BodyUnknown(
        f"{why}, so silence on the leg buses cannot tell unpowered legs from the stand. Set lower: in "
        f"config/robot.yaml (legs, wheels or stand), or release the stops, run "
        f"`sysid.bench power-clear --channel {power_channel}` and start again"
    )


def _legs_answering(buses: Mapping[int, Bus], sleep: Callable[[float], None]) -> list[str]:
    """The codes of the leg actuators that answer one GET_ID each, the first leg joint on each leg bus."""
    answered = []
    for bus in sorted({joint.can_bus for joint in LEGS.lower_joints}):
        joint = next(j for j in LEGS.lower_joints if j.can_bus == bus)
        try:
            if bus in buses and scan(buses[bus], sleep, [joint.can_id]):
                answered.append(joint.code)
        except BusError:
            continue  # nothing acknowledges: no legs on this bus
    return answered


class RealHardware:
    def __init__(self, config: RealConfig | None = None) -> None:
        self._lock = claim_actuators()  # before any CAN socket: nothing may touch a running robot's actuators (SW7)
        self._opened = ExitStack()
        """Everything _open opened, closed in reverse. A start that failed part way left its CAN sockets and the IMU
        reader's thread open, and a close that raised skipped the rest (Neon review 2026-12-02, M7)."""
        try:
            self._open(config)
        except BaseException:
            try:
                self._opened.close()
            except Exception:
                pass  # best effort: the start's own error is the one to report
            finally:
                release_actuators(self._lock)
            raise

    def _open(self, config: RealConfig | None) -> None:
        self.config = config or RealConfig.load()
        opened = lambda part: self._opened.enter_context(closing(part))  # noqa: E731
        self.buses: dict[int, Bus] = {
            bus: opened(SocketCanBus(channel)) for bus, channel in self.config.can_channels.items()
        }
        self._power = opened(SocketCanBus(self.config.power_channel))
        # The board first: whether motor power is on decides whether a silent leg bus means anything (R3-SW-1)
        status = powerboard.read_status(self._power, time.monotonic, time.sleep)
        self.body: Body = choose_body(
            self.buses,
            self.config.lower,
            None if status is None else status.motor_power_on,
            power_channel=self.config.power_channel,
        )
        overcurrent = powerboard.overcurrent_setting(self.body)
        setup = powerboard.configure(
            self._power,
            self.config.power_source,
            time.monotonic,
            time.sleep,
            overcurrent=overcurrent,
            channel=self.config.power_channel,
        )
        try:
            self._board = powerboard.Monitor(
                self._power,
                self.config.power_source,
                time.monotonic,
                LIMITS.battery_timeout,
                setup.key_cycle_owed,
                query_after=LIMITS.battery_query_after,
                overcurrent=overcurrent,
                answered=setup.answered,
                lost_readbacks=setup.lost_readbacks,
                channel=self.config.power_channel,
            )
            self._imu = opened(SerialReader(self.config.imu_port, time.monotonic))
            self._servos = opened(ServoBus(self.config.servo_port, self.config.servos))
        except Exception as error:
            if setup.readback_lost is not None and powerboard.readback_lost_of(error) is None:
                raise powerboard.PowerStartupFailed(str(error), readback_lost=setup.readback_lost) from error
            raise

    def now(self) -> float:
        return time.monotonic()

    def sleep_until(self, until: float) -> None:
        if not math.isfinite(until):
            return
        remaining = until - time.monotonic()
        if not math.isfinite(remaining) or remaining <= 0.0:
            return
        try:
            time.sleep(remaining)
        except OverflowError:
            return

    def pace(self, until: float) -> None:
        self.sleep_until(until)

    def read_imu(self) -> ImuSample | None:
        taken = self._imu.take()
        if taken is None:
            return None
        arrived, packet = taken
        mount = self.config.imu_mount
        return ImuSample(arrived, rotate(packet.quaternion, mount), rotate_vector(mount, packet.gyro))

    def imu_report(self) -> dict:
        return self._imu.report()

    @property
    def power_channel(self) -> str:
        """The SocketCAN channel configured for the power board in config/robot.yaml."""
        return self.config.power_channel

    @property
    def imu_trim(self) -> list[float]:
        """The level trim in config/robot.yaml, degrees of pitch and roll, for status (TKS-6)."""
        return list(self.config.imu_trim)

    def estop_pressed(self) -> bool:
        return self._imu.estop()

    def bridge_alive(self) -> bool:
        return self._imu.alive()

    def resistor_hot(self) -> bool:
        return self._imu.resistor_hot()

    def battery(self) -> BatteryReading | None:
        report = self._board.poll()
        return None if report is None else BatteryReading(report.status.battery_voltage, report.time)

    def motor_power(self) -> MotorPowerReading | None:
        report = self._board.poll()
        return None if report is None else MotorPowerReading(report.status.motor_power_on, report.time)

    def cut_motor_power(self) -> None:
        self._power.send(powerboard.control(motor_power=False))

    def board_report(self) -> dict:
        """The power board's own fault names, how often it was set up again after a detected restart or register
        reversion (`restarts`, plus optional `resetups` when mid-run bench-overvoltage latches also re-sent setup),
        any setup error or pending re-setup/read-back, whether a key cycle is owed because a setting changed, any
        lost read-back warning, and optional `voltage_untrusted` / `telemetry_latched` flags."""
        return self._board.report()

    def set_servo(self, name: str, angle: float) -> None:
        self._servos.set_angle(name, angle)

    def servo_angles(self) -> dict[str, float]:
        return self._servos.angles()

    def servo_faults(self) -> dict[str, str]:
        return dict(self._servos.faults)

    def servo_errors(self) -> dict[str, str]:
        return dict(self._servos.errors)

    def can_error_frames(self) -> int:
        """Error frames the CAN controllers reported since start, all buses together, for status (M7)."""
        return sum(getattr(bus, "error_frames", 0) for bus in (*self.buses.values(), self._power))

    def close(self) -> None:
        try:
            self._opened.close()  # every part, even after one raised
        finally:
            release_actuators(self._lock)  # even if a close raised (RL-2)
