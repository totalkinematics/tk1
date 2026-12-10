"""Everything the control loop touches on the machine, behind one interface.

`RealHardware` (lowlevel.real) opens SocketCAN and serial ports. `sim.world.SimRobot` implements the
same interface on MuJoCo. Time is part of the interface: the simulated robot advances physics inside
`sleep_until`, so a control loop written against it runs the same code path as on the robot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from lowlevel.bus import Bus
from spec.robot import Body


@dataclass(frozen=True)
class ImuSample:
    time: float
    quaternion: tuple[float, float, float, float]
    """Base orientation in the world, as w, x, y, z."""
    gyro: tuple[float, float, float]
    """Angular velocity in the base frame, rad/s."""

    @property
    def gravity(self) -> tuple[float, float, float]:
        """Unit gravity direction in the base frame. (0, 0, -1) when upright."""
        w, x, y, z = self.quaternion
        return (-2.0 * (x * z - w * y), -2.0 * (y * z + w * x), -(1.0 - 2.0 * (x * x + y * y)))


@dataclass(frozen=True)
class BatteryReading:
    volts: float
    time: float
    """When the power board's report arrived, on the same clock as `Hardware.now`."""


@dataclass(frozen=True)
class MotorPowerReading:
    on: bool
    """Whether the power board reports its actuator branches powered."""
    time: float
    """When that report arrived, on the same clock as `Hardware.now`."""


class Hardware(Protocol):
    buses: dict[int, Bus]
    """CAN bus number from spec.robot.LIMBS to the open bus."""
    body: Body
    """The modules this hardware is assembled from. Everything above reads the joint set from here."""

    def now(self) -> float: ...

    def sleep_until(self, time: float) -> None: ...

    def pace(self, time: float) -> None:
        """Wait on the wall clock until `time`, touching no robot state, so it is safe outside the daemon's lock.
        `sleep_until` called afterwards then returns at once on the robot."""
        ...

    def read_imu(self) -> ImuSample | None:
        """The newest IMU sample, or None if nothing new has arrived."""
        ...

    def imu_report(self) -> dict:
        """How the IMU link is doing, for status: packets per second over the last second (`imu_hz`), sequence
        numbers that never arrived (`imu_gaps`), packets dropped for a bad CRC (`imu_crc_drops`) and serial errors
        survived (`imu_reopens`). Empty where there is no link to measure."""
        ...

    def estop_pressed(self) -> bool: ...

    def bridge_alive(self) -> bool:
        """True while the IMU bridge keeps sending. A silent bridge reads as a pressed stop, so the robot damps, but it
        says nothing about the stop circuit, so the stop-path cross-check must not count it."""
        ...

    def resistor_hot(self) -> bool:
        """True while the dump resistor's thermal cutoff 1 reads open on its own bridge input. False while the bridge is
        silent: silence is named as the bridge, not as heat. A stop of its own, kept out of the stop-path cross-check:
        the daemon damps and switches motor power off at the board itself (Fable R3 R3-PW-6)."""
        ...

    def battery(self) -> BatteryReading | None:
        """The newest pack voltage from the power board and when it arrived, or None if it has never reported. The
        supervisor, not the hardware, decides when a reading is too old to trust."""
        ...

    def motor_power(self) -> MotorPowerReading | None:
        """Whether the power board last reported motor power on, and when, or None before its first report."""
        ...

    def cut_motor_power(self) -> None:
        """Ask the power board to switch the actuator branches off, leaving its 12 V and 24 V outputs on. `power-clear`
        switches them back on. Called by SafeRobot after a held battery trip (PWR-07)."""
        ...

    def board_report(self) -> dict:
        """The power board's fault names (`faults`), times it was set up again after a detected board restart or
        register reversion (`restarts`: silence, two consecutive queried replies, or periodic verify mismatch), an
        optional total re-setup count (`resetups`) when mid-run bench-overvoltage latches also re-sent setup without
        a restart, why the last setup did not go as configured (`setup_error`), what to do when a setting changed
        and the old one may still act (`key_cycle_owed`, None otherwise), an optional `readback_lost` warning
        when startup setup or mid-run re-setup `READ_PARAM` replies timed out, and optional `voltage_untrusted` /
        `voltage_untrusted_reason` / `volts_order_unproven` / `telemetry_latched` / `latched_raw_volts` fields when
        voltage telemetry cannot be trusted to clear `Supervisor.battery_cut`, for status."""
        ...

    def set_servo(self, name: str, angle: float) -> None: ...

    def servo_angles(self) -> dict[str, float]: ...

    def servo_faults(self) -> dict[str, str]:
        """Servos left limp (torque off) because their limits could not be verified at start, with the reason. A limp
        gripper ignores its goals, so a pick with it would close on nothing (Fable R3 R3-SW-5)."""
        ...

    def servo_errors(self) -> dict[str, str]:
        """Servos whose last reply carried error bits, named: overload, overheat and the rest. Reported only, not acted
        on: an overloaded gripper must still be able to open (Neon review 2026-12-02, M6)."""
        ...

    def close(self) -> None: ...
