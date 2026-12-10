"""The simulated robot: MuJoCo physics behind the same buses and sensors as the real one."""

from __future__ import annotations

import base64
import contextlib
import math
import queue
import threading
import time
import weakref
from collections.abc import Mapping, Sequence
from concurrent.futures import Future

import mujoco
import numpy as np

from lowlevel.bus import Bus, BusError, LocalBus
from lowlevel.hardware import BatteryReading, ImuSample, MotorPowerReading
from sim.actuator import SimActuator
from sim.estimate import estimated_bodies
from sim.model import (
    INERTIALS_JSON,
    LinkBody,
    Prop,
    body_inertial,
    build_mjcf,
    load_inertials,
    set_hand_payload,
)
from spec.robot import CONTROL_RATE_HZ, HOST_CAN_ID, LEGS, SERVO_JOINTS, Body

RESYNC_BEHIND = 2.0 / CONTROL_RATE_HZ
"""Realtime only: once the wall clock is this far ahead of simulated time, simulated time resyncs to it instead of
running the missed ticks back to back (Fable R2 SN2-1: a 120 ms stall was followed by about 100 ticks in a burst)."""

_DIVERGENCE_WARNINGS = (
    int(mujoco.mjtWarning.mjWARN_BADQPOS),
    int(mujoco.mjtWarning.mjWARN_BADQVEL),
    int(mujoco.mjtWarning.mjWARN_BADQACC),
    int(mujoco.mjtWarning.mjWARN_BADCTRL),
    int(mujoco.mjtWarning.mjWARN_CONTACTFULL),
    int(mujoco.mjtWarning.mjWARN_CNSTRFULL),
)


def default_bodies() -> dict[str, LinkBody]:
    return load_inertials() if INERTIALS_JSON.exists() else estimated_bodies()


class RenderThread:
    """One thread that owns a MuJoCo renderer from creation to close. Jobs come in a queue and get the renderer.

    A daemon thread: if the interpreter exits while it waits, it is dropped without touching OpenGL, which is what
    keeps a renderer from ever being closed on the wrong thread.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        self._jobs: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._stopped = False
        self._thread = threading.Thread(target=self._run, args=(model,), name="render", daemon=True)
        self._thread.start()

    def _run(self, model: mujoco.MjModel) -> None:
        renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        """One per frame size asked for: a renderer draws at the size it was made with (Neon review 2026-12-02, M13).
        A size past the model's offscreen buffer, 640 x 480, is refused with MuJoCo's ValueError."""
        try:
            while (job := self._jobs.get()) is not None:
                work, (width, height), result = job
                try:
                    if (width, height) not in renderers:
                        renderers[width, height] = mujoco.Renderer(model, height, width)
                    result.set_result(work(renderers[width, height]))
                except Exception as failure:
                    result.set_exception(failure)
        finally:
            with self._lock:
                self._stopped = True
            while True:
                try:
                    pending = self._jobs.get_nowait()
                except queue.Empty:
                    break
                if pending is not None:
                    _, _, result = pending
                    if not result.done():
                        result.set_exception(RuntimeError("render thread is stopped"))
            for renderer in renderers.values():
                renderer.close()

    def call(self, work, width: int = 640, height: int = 480):
        result: Future = Future()
        with self._lock:
            if self._stopped or not self._thread.is_alive():
                raise RuntimeError("render thread is stopped")
            self._jobs.put((work, (width, height), result))
        return result.result()

    def stop(self) -> None:
        with self._lock:
            if not self._stopped:
                self._stopped = True
                self._jobs.put(None)
            thread = self._thread
        if thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=5.0)


class SimRobot:
    """Implements lowlevel.hardware.Hardware on a MuJoCo model built from the spec."""

    def __init__(
        self,
        bodies: Mapping[str, LinkBody] | None = None,
        body: Body = LEGS,
        floating: bool | None = None,
        props: Sequence[Prop] = (),
        initial: Mapping[str, float] | None = None,
        base_height: float | None = None,
        realtime: bool = False,
    ) -> None:
        self.realtime = realtime
        self.resyncs = 0
        """Realtime only: times simulated time fell more than RESYNC_BEHIND behind the wall clock and was resynced."""
        self.physics_seconds = 0.0
        """Wall seconds spent in sleep_until, stepping physics and pacing. The daemon takes them out of a tick's own
        work: the robot has no physics to step (review 2026-12-01, TKC-4)."""
        self.body = body
        self.floating = body.floating if floating is None else floating
        self.model = mujoco.MjModel.from_xml_string(
            build_mjcf(dict(bodies or default_bodies()), body, floating=self.floating, props=props)
        )
        self.data = mujoco.MjData(self.model)
        self.actuators: dict[str, SimActuator] = {}
        nodes: dict[int, list[SimActuator]] = {}
        for joint in body.joints:
            node = SimActuator(joint.can_id, joint.actuator, HOST_CAN_ID)
            self.actuators[joint.name] = node
            nodes.setdefault(joint.can_bus, []).append(node)
        self.buses: dict[int, Bus] = {bus: LocalBus(list(members)) for bus, members in nodes.items()}
        self._qpos = {j.name: self.model.joint(j.name).qposadr[0] for j in body.joints}
        self._dof = {j.name: self.model.joint(j.name).dofadr[0] for j in body.joints}
        self._ctrl = {j.name: self.model.actuator(j.name).id for j in body.joints}
        self._servo_ctrl = {s.name: self.model.actuator(s.name).id for s in SERVO_JOINTS}
        self._servo_qpos = {s.name: self.model.joint(s.name).qposadr[0] for s in SERVO_JOINTS}
        self._imu_site = self.model.site("imu").id
        self._bare_hands = {side: body_inertial(self.model, f"{side}_hand") for side in ("left", "right")}
        self.estop = False
        self.stop_wiring_broken = False
        """Set True to model a hardware stop path that fails: the stop reads pressed but motor power stays on."""
        self.power_latched = False
        """Set True to model the power board holding motor power off after a stop until it is cleared."""
        self.bridge_connected = True
        """Set False to model a silent IMU bridge: no IMU, the stop reads pressed, motor power untouched."""
        self.resistor_cutoff_open = False
        """Set True to model a hot dump resistor: its thermal cutoff 1 reads open on its own bridge input. The e-stop
        flag and the hardware loop are untouched; the daemon must stop and cut motor power itself (Fable R3 R3-PW-6)."""
        self.battery_volts: float | None = 46.0
        """Simulated pack volts. Tests lower it to exercise the low-battery rules, or set None for a silent board."""
        self.limp_servos: dict[str, str] = {}
        """Servos to report limp, with the reason, as the real servo bus does when a gripper's limits fail to verify."""
        self._render_thread: RenderThread | None = None
        self._render_lock = threading.Lock()
        self._closed = False
        self.imu_connected = True
        self._diverged = False
        self._last_finite_time = 0.0
        self._warn_counts = tuple(0 for _ in _DIVERGENCE_WARNINGS)
        self.reset(initial, base_height)

    def _state_diverged(self) -> bool:
        current = float(self.data.time)
        if not math.isfinite(current) or current < self._last_finite_time:
            return True
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            return True
        return any(
            int(self.data.warning[w].number) > prev
            for w, prev in zip(_DIVERGENCE_WARNINGS, self._warn_counts, strict=True)
        )

    @property
    def diverged(self) -> bool:
        """Latched True when MuJoCo reports numerical divergence or arena overflow
        (BADQPOS/BADQVEL/BADQACC/BADCTRL/CONTACTFULL/CNSTRFULL), auto-resets, encounters
        non-finite qpos/qvel or simulation clock, or rewinds simulated time."""
        if not self._diverged and self._state_diverged():
            self._latch_diverged(fallback_time=self._last_finite_time)
        return self._diverged

    @diverged.setter
    def diverged(self, value: bool) -> None:
        self._diverged = bool(value)

    def reset(self, angles: Mapping[str, float] | None = None, base_height: float | None = None) -> None:
        """Start again at time 0 in a pose: the clock, the IMU's last sample, every actuator and the power board's latch
        as when built. A reset kept the IMU's last sample time, so read_imu() gave nothing until the new clock passed
        the old one, and kept each actuator's mode, setpoint, watchdog, faults and heat (Neon review 2026-12-02, M13).
        The switches a test sets to model the hardware (the e-stop, broken wiring, a silent bridge or IMU, a hot
        resistor, the battery, limp servos) are left as they are."""
        mujoco.mj_resetData(self.model, self.data)
        self._wall_start = time.monotonic()
        self._imu_time = -1.0
        self.power_latched = False
        self._diverged = False
        self._last_finite_time = 0.0
        self._warn_counts = tuple(int(self.data.warning[w].number) for w in _DIVERGENCE_WARNINGS)
        self.resyncs = 0
        for bus in self.buses.values():
            bus.clear()  # a reply queued before the reset is not the new run's (Neon re-check 2026-12-02, tk1-skills-4 R1)
        for node in self.actuators.values():
            node.restart()
            node.powered = self._motor_power_on()  # a pressed e-stop still holds the branches off (R1)
            if self.battery_volts is not None:
                node.bus_voltage = self.battery_volts
        angles = {j.name: j.default for j in self.body.joints} if angles is None else angles
        for name, value in angles.items():
            self.data.qpos[self._qpos[name]] = value
        mujoco.mj_forward(self.model, self.data)
        if self.floating:
            root = int(self.model.joint("root").qposadr[0])
            if base_height is None and self.body.lower == "legs":
                soles = [self.data.site(f"{side}_sole").xpos[2] for side in ("left", "right")]
                self.data.qpos[root + 2] -= min(soles) - 0.002
            elif base_height is None:
                self.data.qpos[root + 2] = self.body.base_height + 0.001
            else:
                self.data.qpos[root + 2] = base_height
            mujoco.mj_forward(self.model, self.data)
        for joint in self.body.joints:
            self._sync(joint.name, joint.sign)

    def _sync(self, name: str, sign: float) -> None:
        node = self.actuators[name]
        node.position = sign * float(self.data.qpos[self._qpos[name]])
        node.velocity = sign * float(self.data.qvel[self._dof[name]])

    def now(self) -> float:
        current = float(self.data.time)
        if not math.isfinite(current) or current < self._last_finite_time:
            if not self._diverged:
                self._latch_diverged(fallback_time=self._last_finite_time)
            else:
                self.data.time = self._last_finite_time
            return self._last_finite_time
        if not self._diverged and self._state_diverged():
            self._latch_diverged(fallback_time=current)
            return self._last_finite_time
        self._last_finite_time = current
        return current

    def _latch_diverged(self, fallback_time: float | None = None) -> None:
        """Latch divergence, preserve a monotonic finite clock, cut actuator power, and drain stale CAN replies."""
        self._diverged = True
        floor = self._last_finite_time
        if fallback_time is not None and math.isfinite(fallback_time) and fallback_time > floor:
            floor = fallback_time
        after_time = float(self.data.time)
        if not math.isfinite(after_time) or after_time < floor:
            self.data.time = floor
            now = floor
        else:
            now = after_time
        self._last_finite_time = max(self._last_finite_time, now)
        self._warn_counts = tuple(int(self.data.warning[w].number) for w in _DIVERGENCE_WARNINGS)
        for node in self.actuators.values():
            node.powered = False
            node.output_torque(now)
        for bus in self.buses.values():
            with contextlib.suppress(BusError):
                bus.receive()

    def step(self) -> None:
        """One physics step, with every actuator closing its own loop first, as the real ones do."""
        now = self.now()
        if self._diverged:
            return
        powered = self._motor_power_on()
        for joint in self.body.joints:
            self._sync(joint.name, joint.sign)
            node = self.actuators[joint.name]
            node.powered = powered
            if self.battery_volts is not None:
                node.bus_voltage = self.battery_volts
            self.data.ctrl[self._ctrl[joint.name]] = joint.sign * node.output_torque(now)
            node.heat(self.model.opt.timestep)
        before_warn = tuple(int(self.data.warning[w].number) for w in _DIVERGENCE_WARNINGS)
        mujoco.mj_step(self.model, self.data)
        after_time = float(self.data.time)
        warn_grew = any(
            int(self.data.warning[w].number) > prev for w, prev in zip(_DIVERGENCE_WARNINGS, before_warn, strict=True)
        )
        bad_state = (
            not math.isfinite(after_time)
            or after_time < now
            or not np.isfinite(self.data.qpos).all()
            or not np.isfinite(self.data.qvel).all()
        )
        if warn_grew or bad_state:
            self._latch_diverged(fallback_time=now)
        elif after_time >= self._last_finite_time:
            self._last_finite_time = after_time

    def sleep_until(self, until: float) -> None:
        began = time.perf_counter()
        now = self.now()
        if not math.isfinite(until) and not self._diverged:
            self._latch_diverged(fallback_time=now)
        while not self.diverged and self.now() < until - 1e-9:
            self.step()
        if self.diverged:
            now = self.now()
            if math.isfinite(until) and until > now:
                # Physics is frozen after divergence (zero further mj_step calls and no clock rewind),
                # while the monotonic clock still advances so control periods and callers make forward progress
                # as SafeRobot/Supervisor trips immediately on hardware.diverged.
                self.data.time = until
                self._last_finite_time = max(self._last_finite_time, until)
                now = until
            for node in self.actuators.values():
                node.powered = False
                node.output_torque(now)
        self.pace(self.now())
        self.physics_seconds += time.perf_counter() - began

    def pace(self, until: float) -> None:
        """Realtime only: wait until the wall clock catches up with simulated time `until`. Steps no physics."""
        if self.realtime and math.isfinite(until):
            ahead = until - (time.monotonic() - self._wall_start)
            if ahead > 0.0:
                time.sleep(ahead)
            elif -ahead > RESYNC_BEHIND:  # as next_period does on the robot: resume on time, counted, no burst
                self._wall_start -= ahead
                self.resyncs += 1

    def read_imu(self) -> ImuSample | None:
        if self.diverged or not self.imu_connected or not self.bridge_connected or self.now() <= self._imu_time:
            return None
        self._imu_time = self.now()
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, self.data.site_xmat[self._imu_site])
        gyro = self.data.sensor("imu_gyro").data
        return ImuSample(self._imu_time, tuple(float(v) for v in quaternion), tuple(float(v) for v in gyro))

    def imu_report(self) -> dict:
        """The simulated IMU has no serial link to measure."""
        return {}

    def estop_pressed(self) -> bool:
        return self.estop or not self.bridge_connected

    def bridge_alive(self) -> bool:
        return self.bridge_connected

    def resistor_hot(self) -> bool:
        return self.resistor_cutoff_open and self.bridge_connected

    def battery(self) -> BatteryReading | None:
        """Always fresh while the simulated board reports; None once a test silences it."""
        return None if self.battery_volts is None else BatteryReading(self.battery_volts, self.now())

    def motor_power(self) -> MotorPowerReading | None:
        """The hardware stop cuts motor power while the stop reads pressed, unless a test breaks its wiring."""
        return MotorPowerReading(self._motor_power_on(), self.now())

    def cut_motor_power(self) -> None:
        """The board holds motor power off until a power-clear, as after a stop."""
        self.power_latched = True

    def board_report(self) -> dict:
        """The simulated board raises no faults of its own and never restarts."""
        return {"faults": [], "restarts": 0, "setup_error": None, "key_cycle_owed": None}

    def _motor_power_on(self) -> bool:
        if self.diverged:
            return False
        return self.stop_wiring_broken or (not self.estop and not self.power_latched)

    def set_servo(self, name: str, angle: float) -> None:
        idx = self._servo_ctrl[name]
        value = float(angle)
        if not math.isfinite(value):
            raise ValueError(f"servo {name!r} angle must be finite, got {angle!r}")
        if self.diverged:
            return
        self.data.ctrl[idx] = value

    def servo_angles(self) -> dict[str, float]:
        if self.diverged:
            return {}
        out: dict[str, float] = {}
        for name, index in self._servo_qpos.items():
            angle = float(self.data.qpos[index])
            if math.isfinite(angle):
                out[name] = angle
        return out

    def servo_faults(self) -> dict[str, str]:
        return dict(self.limp_servos)

    def close(self) -> None:
        pending: BaseException | None = None
        for bus in self.buses.values():
            try:
                bus.close()
            except BaseException as exc:
                if pending is None or (isinstance(pending, Exception) and not isinstance(exc, Exception)):
                    pending = exc
        with self._render_lock:
            self._closed = True
            thread, self._render_thread = self._render_thread, None
        if thread is not None:
            try:
                thread.stop()
            except BaseException as exc:
                if pending is None or (isinstance(pending, Exception) and not isinstance(exc, Exception)):
                    pending = exc
        if pending is not None:
            raise pending

    def render(self, name: str, width: int = 640, height: int = 480, depth: bool | None = None) -> dict:
        """A frame from a camera: colour, or metres as float32 when `depth` is set. Unset, the 'depth' camera gives depth.

        An OpenGL context belongs to the thread that made it, and callers such as the daemon's RPC handlers and the
        MCP server run on many threads. So the renderer lives and dies on one thread of its own (RenderThread).
        """
        if self.diverged:
            raise RuntimeError("simulation diverged: restart the daemon")
        with self._render_lock:
            if self._closed:
                raise RuntimeError("simulated robot is closed")
            if self._render_thread is None:
                self._render_thread = RenderThread(self.model)
                weakref.finalize(self, self._render_thread.stop)
            thread = self._render_thread
        depth = name == "depth" if depth is None else depth
        return thread.call(lambda renderer: self._frame(renderer, name, depth), width, height)

    def _frame(self, renderer: mujoco.Renderer, name: str, depth: bool) -> dict:
        if self.diverged:
            raise RuntimeError("simulation diverged: restart the daemon")
        (renderer.enable_depth_rendering if depth else renderer.disable_depth_rendering)()
        opt = mujoco.MjvOption()
        opt.sitegroup[:] = 0
        renderer.update_scene(self.data, camera=name, scene_option=opt)
        image = renderer.render()
        fovy = float(self.model.cam_fovy[self.model.camera(name).id])
        return {
            "width": image.shape[1],
            "height": image.shape[0],
            "fovy_degrees": fovy,
            "dtype": str(image.dtype),
            "data": base64.b64encode(np.ascontiguousarray(image).tobytes()).decode(),
        }

    def base_height(self) -> float:
        return float(self.data.body("base").xpos[2])

    def base_position(self) -> np.ndarray:
        return self.data.body("base").xpos.copy()

    def tilt(self) -> float:
        """Angle between the base Z axis and vertical, radians."""
        xmat = self.data.body("base").xmat
        if not np.isfinite(xmat).all():
            return math.nan
        return float(np.arccos(np.clip(float(xmat[8]), -1.0, 1.0)))

    def joint_angle(self, name: str) -> float:
        return float(self.data.qpos[self._qpos[name]])

    def joint_torque(self, name: str) -> float:
        return float(self.data.actuator_force[self._ctrl[name]])

    def prop_position(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def set_hand_payload(self, side: str, kg: float) -> None:
        if self.diverged:
            raise RuntimeError("simulation diverged: restart the daemon")
        set_hand_payload(self.model, self.data, side, kg, bare=self._bare_hands[side])

    def phone_pose(self) -> list[float]:
        """The head phone's camera pose as ARKit reports it: a 4x4 transform, column-major, y up, looking down -z.

        MuJoCo's world is z up; ARKit's is y up with z toward the viewer, so (x, y, z) here is (x, z, -y) there.
        Both put the camera looking down its own -z, image right +x, image up +y. Returns [] when the simulation
        has diverged or the camera transform is non-finite.
        """
        if self.diverged:
            return []
        camera = self.model.camera("phone_rear").id
        cam_xmat = self.data.cam_xmat[camera]
        cam_xpos = self.data.cam_xpos[camera]
        if not (np.isfinite(cam_xmat).all() and np.isfinite(cam_xpos).all()):
            return []
        to_arkit = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        pose = np.eye(4)
        pose[:3, :3] = to_arkit @ cam_xmat.reshape(3, 3)
        pose[:3, 3] = to_arkit @ cam_xpos
        if not np.isfinite(pose).all():
            return []
        return [float(v) for v in pose.T.reshape(-1)]
