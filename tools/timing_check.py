"""The mini PC's arrival check: does this machine keep the control period while the robot walks?

Run it on the N100, inside its return window, against the simulated robot started under the service unit's own
limits (config/tk1-timing.service is config/tk1-daemon.service with `--sim --body legs --realtime`):

    sudo cp config/tk1-timing.service /etc/systemd/system/ && sudo systemctl daemon-reload
    sudo modprobe vcan && sudo ip link add vcan0 type vcan && sudo ip link set vcan0 up
    sudo systemctl start tk1-timing
    stress-ng --cpu 3 --taskset 0-2 --timeout 600s &
    uv run --frozen python -m tools.timing_check
    sudo systemctl stop tk1-timing

A daemon typed into a shell cannot be the check: a login shell's real-time priority limit is 0, so the kernel refuses
SCHED_FIFO there and `--sim` runs on without it (Fable R3 R3-SW-3, R3-SN-1). Keep stress-ng's timeout at 600 s (matching
`--seconds`) so it exits before `vcan_cost()` measures CAN overhead at normal scheduling priority.

It times the real control tick. It stands the robot, then makes it step for ten minutes, so the walking policy infers
at 50 Hz and every joint is commanded at 250 Hz, while this process polls `status` 50 times a second as a skill does.
A daemon left damping only sends damping frames. The command is a turn in place at 0.3 rad/s so it exercises the
50 Hz policy and 250 Hz control loop continuously in one spot without depending on gait clearance or pre-retrain
forward-walk overload trips that have nothing to do with this machine (R3-AC-1; since the carry retrain, forward
walking at 0.2 m/s uses 0.00 of the ankle pitch's overload allowance over 600 s).

It judges wall-clock gaps between tick starts, counted from when the run began, not since the daemon started.
`loop_overloaded` is not judged: with `--sim` it reads simulated time and cannot move.

A gap says nothing about headroom, so it also judges how long a tick takes. The daemon times each tick's own work, the
simulator's physics left out (`tick_busy_p99_ms`). The simulated robot has no CAN in it, and the real daemon sends 22
frames and reads their replies every tick through `SocketCanBus`; this sends and reads that many on the virtual
interface vcan0 and times them (Fable R4 R4-SW-2). The two 99% figures added are the real tick, and it fails above
BUSY_LIMIT_MS, 0.75 of the 4 ms period (review 2026-12-01, TKC-4). vcan0 must be up: without it the run is inconclusive.

Exit status: 0 pass, 1 fail or inconclusive (the reason is printed), 2 the daemon is not answering.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lowlevel.bus import Bus, Frame, SocketCanBus
from lowlevel.client import WALK_REFRESH, DaemonNotAnswering, RobotLink, TcpLink
from lowlevel.control import RAMP_SECONDS, RAMPING, START_TURN
from lowlevel.daemon import HOST, PORT, TICK_GAPS_KEPT
from lowlevel.safety import WAKING
from spec.robot import CONTROL_RATE_HZ, LEGS

POLL = 0.02
"""Seconds between status reads: the rate a skill polls at."""
GAP_MAX_MS = 8.0
"""Two control periods. A longer gap between tick starts is a missed period."""
GAP_P999_MS = 5.0
BUSY_LIMIT_MS = 0.75 * 1000.0 / CONTROL_RATE_HZ
"""A real tick's own work plus its CAN traffic, 99% of ticks, may use this much of the period. The rest is margin for
the moments the 99% leaves out."""
CPU_MAX_C = 85.0
"""Above this the N100 is near its throttle point and the timing no longer describes a cool machine."""
P999_WINDOW = TICK_GAPS_KEPT / CONTROL_RATE_HZ
"""Seconds of tick gaps behind the daemon's 99.9th percentile. Readings this early in the run still hold older gaps."""
THERMAL = Path("/sys/class/thermal")
GOVERNOR = Path("/sys/devices/system/cpu/cpu3/cpufreq/scaling_governor")


def cpu_celsius(root: Path = THERMAL) -> float | None:
    """The hottest thermal zone, C, or None where the kernel shows none (not Linux)."""
    readings = []
    for zone in sorted(root.glob("thermal_zone*/temp")):
        try:
            readings.append(int(zone.read_text()) / 1000.0)
        except (OSError, ValueError):
            continue
    return max(readings) if readings else None


def governor(path: Path = GOVERNOR) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


@dataclass
class Run:
    """What one run measured. Every count is from the run's start to its end."""

    seconds: float
    scheduling_error: str | None
    gap_max_ms: float
    """The longest gap between tick starts during the run."""
    gap_max_exact: bool
    """False when no gap in the run beat the daemon's maximum from before it: then `gap_max_ms` is an upper bound."""
    gap_p999_ms: float | None
    busy_p99_ms: float | None
    """The largest of the daemon's tick_busy_p99_ms read during the run: one tick's own work, physics left out."""
    gaps_over_6ms: int
    gaps_over_20ms: int
    resyncs: int
    polls: int
    stopped: str | None
    """Why the robot stopped stepping part way, or None. A run that did not step the whole time timed an idle loop."""
    cpu_c: float | None = None
    governor: str | None = None

    def judge(self) -> list[str]:
        problems = []
        if self.scheduling_error is not None:
            problems.append(
                f"no real-time scheduling ({self.scheduling_error}). Start the daemon with "
                "'sudo systemctl start tk1-timing', never from a shell"
            )
        if self.stopped is not None:
            problems.append(f"inconclusive: the robot stopped stepping after {self.seconds:.0f} s ({self.stopped})")
        if not self.gap_max_ms < GAP_MAX_MS:
            bound = "" if self.gap_max_exact else " at most"
            problems.append(f"longest tick gap{bound} {self.gap_max_ms:.1f} ms, limit {GAP_MAX_MS:.0f}")
        if self.gap_p999_ms is not None and not self.gap_p999_ms < GAP_P999_MS:
            problems.append(f"99.9% of tick gaps under {self.gap_p999_ms:.1f} ms, limit {GAP_P999_MS:.0f}")
        if self.gaps_over_20ms:
            problems.append(f"{self.gaps_over_20ms} tick gap(s) over 20 ms")
        if self.resyncs:
            problems.append(f"the simulation fell behind the wall clock {self.resyncs} time(s)")
        if self.cpu_c is not None and self.cpu_c > CPU_MAX_C:
            problems.append(f"CPU reached {self.cpu_c:.0f} C, limit {CPU_MAX_C:.0f}")
        return problems

    def report(self) -> str:
        bound = "" if self.gap_max_exact else "at most "
        p999 = "not read" if self.gap_p999_ms is None else f"{self.gap_p999_ms:.2f} ms"
        heat = "CPU temperature not readable here" if self.cpu_c is None else f"CPU peak {self.cpu_c:.0f} C"
        return (
            f"{self.seconds:.0f} s stepping, {self.polls} status polls. Tick gaps: longest {bound}{self.gap_max_ms:.2f} ms, "
            f"99.9% under {p999}, {self.gaps_over_6ms} over 6 ms, {self.gaps_over_20ms} over 20 ms; "
            f"{self.resyncs} resync(s). {heat}, governor {self.governor or 'unknown'}"
        )


def _stand_and_walk(link: RobotLink, pause: Callable[[float], None]) -> str | None:
    """Stand, wait out the ramp, and start walking. Returns the reason if the daemon refuses."""
    reply = link.call("stand")
    if not reply["ok"] and reply["reason"].startswith(WAKING):
        pause(0.2)
        reply = link.call("stand")
    if not reply["ok"]:
        return f"stand refused: {reply['reason']}"
    start = link.call("status")["time"]
    reply = link.call("walk")
    while not reply["ok"] and reply["reason"] == RAMPING and link.call("status")["time"] - start < 2 * RAMP_SECONDS + 2.0:
        pause(0.1)
        reply = link.call("walk")
    return None if reply["ok"] else f"walk refused: {reply['reason']}"


def measure(
    link: RobotLink,
    seconds: float,
    turn: float = START_TURN,
    clock: Callable[[], float] = time.monotonic,
    pause: Callable[[float], None] = time.sleep,
    celsius: Callable[[], float | None] = cpu_celsius,
) -> Run | str:
    """Stand, step for `seconds` of wall time while polling status, and return what the tick timing did meanwhile.
    A string is the reason nothing could be measured."""
    if not seconds > 0.0:  # no polls at all judged as a pass (Neon review 2026-12-02, minor)
        return f"nothing to time: --seconds is {seconds:g}. Give a positive time"
    status = link.call("status")
    if status.get("scheduling") is None:
        return (
            "the daemon runs with no real-time scheduling at all (--no-realtime, or --sim without --realtime). "
            "Start it with 'sudo systemctl start tk1-timing'"
        )
    if not any(status["max_speed"]):
        return f"the daemon runs the {status['body']} body, which has no gait to time. Start it with --body legs"
    refused = _stand_and_walk(link, pause)
    if refused is not None:
        return refused
    before = link.call("status")
    began = clock()
    hottest = celsius()
    last = before
    p999: float | None = None
    busy: float | None = None
    polls, stopped, next_velocity = 0, None, began
    while (elapsed := clock() - began) < seconds:
        if clock() >= next_velocity:
            link.call("set_velocity", turn=turn)
            next_velocity = clock() + WALK_REFRESH
        last = link.call("status")
        polls += 1
        if last["safety"] != "running" or last["behaviour"] != "walk":
            stopped = last["fault"] or f"it is in '{last['behaviour']}'"
            break
        if last["tick_gap_p999_ms"] is not None and (elapsed >= P999_WINDOW or seconds < 2 * P999_WINDOW):
            p999 = max(p999 or 0.0, last["tick_gap_p999_ms"])
            if last.get("tick_busy_p99_ms") is not None:
                busy = max(busy or 0.0, last["tick_busy_p99_ms"])
        if polls % 250 == 0:
            now_c = celsius()
            hottest = now_c if hottest is None else max(hottest, now_c or hottest)
        pause(POLL)
    ran = clock() - began
    try:
        link.call("set_velocity")
    except RuntimeError:
        pass  # the velocity hold lapses on its own
    over_6 = last["tick_gaps_over_6ms"] - before["tick_gaps_over_6ms"]
    grew = last["tick_gap_max_ms"] > before["tick_gap_max_ms"]
    # The daemon's maximum is since it started. If the run beat it, that is the run's own; if no gap passed 6 ms
    # the run stayed under 6; otherwise all that is known is that it stayed under the old maximum.
    longest = last["tick_gap_max_ms"] if grew or over_6 else min(6.0, last["tick_gap_max_ms"])
    return Run(
        seconds=ran,
        scheduling_error=last["scheduling"]["error"],
        gap_max_ms=longest,
        gap_max_exact=grew,
        gap_p999_ms=p999,
        busy_p99_ms=busy if busy is not None else last.get("tick_busy_p99_ms"),
        gaps_over_6ms=over_6,
        gaps_over_20ms=last["tick_gaps_over_20ms"] - before["tick_gaps_over_20ms"],
        resyncs=(last.get("pace_resyncs") or 0) - (before.get("pace_resyncs") or 0),
        polls=polls,
        stopped=stopped,
        cpu_c=hottest,
        governor=governor(),
    )


VCAN = "vcan0"
VCAN_FRAMES = len(LEGS.joints)
"""Frames the daemon sends, and replies it reads, every tick on the legged robot: one per actuator."""
VCAN_TICKS = 2500
"""Ten seconds of ticks."""


def vcan_cost(
    open_bus: Callable[[str], Bus] = SocketCanBus,
    platform: str = sys.platform,
    ticks: int = VCAN_TICKS,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[str, float | None]:
    """One line on what VCAN_FRAMES sends and their replies cost the daemon's side per tick through `open_bus`, on
    vcan0, and their 99% figure in ms, None if not measured.

    Two sockets on the interface: the daemon's, which is timed, and a stand-in for the actuators, which is not. It is
    the part of the real tick the simulated robot leaves out; `tick_budget` adds it to the daemon's own work."""
    if not platform.startswith("linux"):
        return f"CAN cost: skipped, SocketCAN and {VCAN} exist only on Linux (this is {platform})", None
    host = None
    try:
        host = open_bus(VCAN)
        robot = open_bus(VCAN)
    except Exception as error:  # python-can raises its own errors and OSError; none of them may change the verdict
        if host is not None:
            host.close()  # the second socket failed: the first was left open (Neon review 2026-12-02, minor)
        return (
            f"CAN cost: skipped, {VCAN} did not open ({error}). Bring it up: sudo modprobe vcan && "
            f"sudo ip link add {VCAN} type vcan && sudo ip link set {VCAN} up"
        ), None
    command, reply = Frame(0x0100FD0B, bytes(8)), Frame(0x02000BFD, bytes(8))
    costs = []
    try:
        for _ in range(ticks):
            start = clock()
            for _ in range(VCAN_FRAMES):
                host.send(command)
            sent = clock()
            arrived = 0
            for _ in range(100):  # the actuators' side, untimed
                arrived += len(robot.receive())
                if arrived >= VCAN_FRAMES:
                    break
            for _ in range(arrived):
                robot.send(reply)
            read_from = clock()
            replies = 0
            for _ in range(100):
                replies += len(host.receive())
                if replies >= arrived:
                    break
            if arrived < VCAN_FRAMES or replies < VCAN_FRAMES:
                # Fewer frames came back than went out: a read of nothing is timed as almost free (Neon minor)
                return (
                    f"CAN cost: not measured, {VCAN} lost frames after {len(costs)} ticks "
                    f"({arrived} of {VCAN_FRAMES} sent arrived, {replies} replies read)"
                ), None
            costs.append((sent - start) + (clock() - read_from))
    except Exception as error:
        return f"CAN cost: not measured, {VCAN} failed after {len(costs)} ticks ({error})", None
    finally:
        host.close()
        robot.close()
    if not costs:
        return f"CAN cost: not measured, no ticks were run on {VCAN}", None
    period = 1000.0 / CONTROL_RATE_HZ
    ms = np.array(costs) * 1000.0
    p99 = float(np.percentile(ms, 99))
    return (
        f"CAN cost: {VCAN_FRAMES} sends and their replies through python-can on {VCAN} take "
        f"{np.median(ms):.2f} ms a tick (99% under {p99:.2f} ms, longest {ms.max():.2f} ms) of the "
        f"{period:.0f} ms period, over {ticks} ticks. The simulated robot above has no CAN; the robot's daemon adds this"
    ), p99


def tick_budget(busy_ms: float | None, can_ms: float | None) -> tuple[str, str | None]:
    """The real tick at 99%: the daemon's own work plus its CAN traffic, against BUSY_LIMIT_MS. A line, and the problem
    or None (TKC-4)."""
    if busy_ms is None or can_ms is None:
        missing = "the daemon's tick_busy_p99_ms" if busy_ms is None else f"the CAN cost (bring {VCAN} up)"
        return f"Tick budget: not judged, {missing} not measured", f"inconclusive: {missing} not measured"
    total = busy_ms + can_ms
    line = (
        f"Tick budget: {busy_ms:.2f} ms of the daemon's own work + {can_ms:.2f} ms of CAN = {total:.2f} ms, 99% of "
        f"ticks; limit {BUSY_LIMIT_MS:.1f} ms"
    )
    if total <= BUSY_LIMIT_MS:
        return line, None
    return line, (
        f"a tick takes {total:.2f} ms ({busy_ms:.2f} own work + {can_ms:.2f} CAN), limit {BUSY_LIMIT_MS:.1f} ms of "
        "the period: drain each bus in one call instead of a recv per frame, or run at 200 Hz"
    )


def main(
    argv: list[str] | None = None,
    link: RobotLink | None = None,
    out: Any = None,
    can_cost: Callable[[], tuple[str, float | None]] = vcan_cost,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=600.0)
    parser.add_argument("--turn", type=float, default=START_TURN, help="rad/s the robot turns in place at while timed")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args(argv)
    out = sys.stdout if out is None else out
    owned = link is None
    try:
        link = TcpLink(args.host, args.port) if link is None else link
    except DaemonNotAnswering as error:
        print(f"{error}. Start it: sudo systemctl start tk1-timing", file=sys.stderr)
        return 2
    try:
        run = measure(link, args.seconds, args.turn)
    except DaemonNotAnswering as error:
        print(str(error), file=sys.stderr)
        return 2
    finally:
        if owned:
            link.close()  # type: ignore[union-attr]
    if isinstance(run, str):
        print(f"FAIL, nothing measured: {run}", file=out)
        return 1
    can_line, can_ms = can_cost()
    budget, over = tick_budget(run.busy_p99_ms, can_ms)
    problems = run.judge() + ([] if over is None else [over])
    print(run.report(), file=out)
    print(can_line, file=out)
    print(budget, file=out)
    print("PASS" if not problems else "FAIL: " + "; ".join(problems), file=out)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
