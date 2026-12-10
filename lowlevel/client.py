"""Client for the robot daemon. Skills and the MCP server use this and nothing lower.

It is also the operator's command line against the running daemon (Fable R2 BP2-09):

    uv run --frozen python -m lowlevel.client status
    uv run --frozen python -m lowlevel.client status --watch --keys safety,fault,loop_overruns,log_dropped_chunks
    uv run --frozen python -m lowlevel.client stand
    uv run --frozen python -m lowlevel.client stop
    uv run --frozen python -m lowlevel.client walk --forward 0.2 --seconds 5
    uv run --frozen python -m lowlevel.client arm-walk --minutes 30
    uv run --frozen python -m lowlevel.client level-imu --seconds 5
    uv run --frozen python -m lowlevel.client clear-parked --side left

arm-walk is the operator's alone, at the robot with it hanging in the hoist. It writes the arming as root through sudo,
which asks for the password at this terminal; the daemon takes no arming over its RPC, and the MCP server has no tool for
it (check 2026-12-02, CRC-1). arm-walk --minutes 0 disarms over the RPC, with no password.

Exit status: 0 done, 1 refused by the daemon (the reason is printed), 2 the daemon is not answering.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Protocol

from lowlevel.control import MIN_COMMAND
from lowlevel.daemon import HOST, PORT, WALK_ARMING
from lowlevel.imu import level_trim
from lowlevel.safety import LIMITS, WAKING

POLL_PAUSE = 0.02
"""Longest pause between status polls on a live daemon: about 50 polls a second instead of a tight loop."""
PRIORITY = frozenset({"stop"})
"""Methods sent on their own connection, so they never queue behind a slow call on the shared one."""
REPLY_MAX = 16 << 20
"""Maximum bytes accepted for one daemon reply line (16 MiB): large enough for a camera frame, bounded against OOM."""
STATUS_INTERVAL_MAX = 86_400.0
"""Longest status --watch interval, seconds (one day): prevents overflowing platform time_t in time.sleep."""


class DaemonNotAnswering(RuntimeError):
    """The daemon did not answer: it is down, restarting or stalled. The link reconnects on the next call."""


class RobotLink(Protocol):
    def call(self, method: str, **params: Any) -> Any: ...

    def pause(self, seconds: float) -> None:
        """Let robot time pass between polls. Sleeps on a live daemon; does nothing where polling drives the clock."""
        ...


def _well_formed(reply: Any, request_id: int) -> bool:
    if not isinstance(reply, dict):
        return False
    reply_id = reply.get("id")
    return type(reply_id) is int and reply_id == request_id and (("result" in reply) != ("error" in reply))


class _Channel:
    """One connection to the daemon. Calls on it are serialised, each reply must carry its request's id and exactly
    one of a result or an error, and a timeout or a bad reply drops the connection so the next call reconnects."""

    def __init__(self, address: tuple[str, int], timeout: float) -> None:
        self._address, self._timeout = address, timeout
        self.lock = threading.Lock()
        self._socket: socket.socket | None = None
        self._file: Any = None
        self._buffer = bytearray()
        self._next_id = 0

    def connect(self) -> None:
        self.drop()
        try:
            sock = socket.create_connection(self._address, timeout=self._timeout)
        except (OSError, UnicodeError) as error:
            host, port = self._address
            raise DaemonNotAnswering(f"the daemon is not answering at {host}:{port}: {error}") from error
        try:
            file = sock.makefile("rwb")
        except BaseException as error:
            try:
                sock.close()
            except OSError:
                pass
            if isinstance(error, OSError):
                host, port = self._address
                raise DaemonNotAnswering(f"the daemon is not answering at {host}:{port}: {error}") from error
            raise
        self._socket = sock
        self._file = file

    def drop(self) -> None:
        file, sock = self._file, self._socket
        self._file = self._socket = None
        self._buffer.clear()
        pending: BaseException | None = None
        for closable in (file, sock):
            if closable is None:
                continue
            try:
                closable.close()
            except OSError:
                pass
            except BaseException as exc:
                if pending is None:
                    pending = exc
        if pending is not None:
            raise pending

    def _read_line(self, deadline: float) -> bytes:
        limit = REPLY_MAX
        read1 = getattr(self._file, "read1", None)
        if read1 is None:
            answer = self._file.readline()
            if len(answer) > limit + (1 if answer.endswith(b"\n") else 0):
                raise ConnectionError(f"the daemon's reply ran past {limit >> 20} MB without ending")
            return answer
        while True:
            nl = self._buffer.find(b"\n")
            if nl != -1:
                line = bytes(self._buffer[: nl + 1])
                del self._buffer[: nl + 1]
                return line
            if len(self._buffer) > limit:
                raise ConnectionError(f"the daemon's reply ran past {limit >> 20} MB without ending")
            left = deadline - time.monotonic()
            if left <= 0.0:
                raise TimeoutError(f"the daemon's reply did not end within {self._timeout:.1f} s")
            if self._socket is not None:
                self._socket.settimeout(left)
            budget = limit + 1 - len(self._buffer)
            chunk = read1(min(65536, budget))
            if not chunk:
                if self._buffer:
                    line = bytes(self._buffer)
                    self._buffer.clear()
                    return line
                return b""
            self._buffer.extend(chunk)

    def call(self, method: str, params: dict[str, Any]) -> Any:
        with self.lock:
            self._next_id += 1
            request_id = self._next_id
            try:
                line = (json.dumps({"id": request_id, "method": method, "params": params}) + "\n").encode()
            except (TypeError, ValueError) as error:
                raise ValueError(f"cannot send {method}: its parameters are not JSON: {error}") from error
            if self._file is None:
                self.connect()
            try:
                deadline = time.monotonic() + self._timeout
                if self._socket is not None:
                    self._socket.settimeout(self._timeout)
                self._file.write(line)
                self._file.flush()
                answer = self._read_line(deadline)
                if not answer:
                    raise ConnectionError("the daemon closed the connection")
                reply = json.loads(answer)
            except (OSError, ValueError, RecursionError) as error:
                self.drop()
                raise DaemonNotAnswering(f"the daemon is not answering: {error}") from error
            except BaseException:
                # An interrupt (e.g. KeyboardInterrupt) between request write and reply read may leave a reply queued
                # on the socket; drop() closes the file/socket so the next call reconnects cleanly (Audit CLI-1).
                self.drop()
                raise
            if not _well_formed(reply, request_id):
                self.drop()
                raise DaemonNotAnswering(f"a malformed reply to request {request_id}, so the link was reset")
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]


class TcpLink:
    """The daemon link, safe to share between threads. Ordinary calls share one connection; `stop` has its own, so it
    reaches the daemon at once even while another thread waits on a slow call."""

    def __init__(self, host: str = HOST, port: int = PORT, timeout: float = 2.0) -> None:
        self._main = _Channel((host, port), timeout)
        self._priority = _Channel((host, port), timeout)
        with self._main.lock:
            self._main.connect()

    def call(self, method: str, **params: Any) -> Any:
        return (self._priority if method in PRIORITY else self._main).call(method, params)

    def pause(self, seconds: float) -> None:
        time.sleep(max(0.0, min(POLL_PAUSE, seconds)))

    def close(self) -> None:
        pending: BaseException | None = None
        for channel in (self._main, self._priority):
            try:
                with channel.lock:
                    channel.drop()
            except BaseException as exc:
                if pending is None:
                    pending = exc
        if pending is not None:
            raise pending


class DirectLink:
    """Calls a daemon in the same process. Tests use it, with the same call path past the socket. The daemon runs its
    own control thread, so waiting means sleeping."""

    def __init__(self, daemon: Any) -> None:
        self._daemon = daemon

    def call(self, method: str, **params: Any) -> Any:
        return self._daemon.call(method, params)

    def pause(self, seconds: float) -> None:
        time.sleep(max(0.0, min(POLL_PAUSE, seconds)))


class SteppingLink:
    """Drives a simulated daemon's clock from the client side: every status poll advances the simulation.

    Skills pace themselves by polling status, so this runs a whole skill deterministically and as fast
    as the machine allows. Start the daemon with `threaded=False`.
    """

    def __init__(self, daemon: Any, ticks_per_poll: int = 25) -> None:
        self._daemon = daemon
        self._ticks = ticks_per_poll

    def call(self, method: str, **params: Any) -> Any:
        if method == "status":
            self._daemon.step(self._ticks)
        return self._daemon.call(method, params)

    def pause(self, seconds: float) -> None:
        """Nothing to wait for: the next status poll advances the clock."""

    def clock(self) -> float:
        """The simulation's clock, seconds: a skill timing a read by the wall took a simulated stall for a quick read."""
        return float(self._daemon.hardware.now())


WALK_REFRESH = 0.2
"""Seconds between velocity requests while `walk --seconds` drives: well inside the daemon's VELOCITY_HOLD."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lowlevel.client", description="Operator commands for the running robot daemon."
    )
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status", help="print every status key, or the --keys given")
    status.add_argument("--watch", action="store_true", help="keep printing, one JSON line per read")
    status.add_argument("--interval", type=float, default=1.0, help="seconds between reads with --watch")
    status.add_argument("--keys", default=None, help="comma-separated status keys to show")
    status.add_argument("--count", type=int, default=None, help=argparse.SUPPRESS)
    commands.add_parser("stand", help="stand up, or recover after a stop")
    commands.add_parser("stop", help="damp every actuator now")
    walk = commands.add_parser("walk", help="start walking; with a velocity and --seconds, drive for that long")
    walk.add_argument("--forward", type=float, default=0.0, help="m/s")
    walk.add_argument("--sideways", type=float, default=0.0, help="m/s, left positive")
    walk.add_argument("--turn", type=float, default=0.0, help="rad/s, left positive")
    walk.add_argument("--seconds", type=float, default=0.0)
    arm = commands.add_parser(
        "arm-walk",
        help="allow walking on legs for a while: only at the robot, with it hanging in the hoist; asks for the sudo "
        "password",
    )
    arm.add_argument(
        "--minutes",
        type=float,
        default=LIMITS.walk_arm_minutes,
        help=f"how long the arming lasts, at most {LIMITS.walk_arm_max_minutes:g}; 0 disarms",
    )
    level = commands.add_parser(
        "level-imu", help="with the torso set level, average the IMU's gravity and print the imu_trim line to paste"
    )
    level.add_argument("--seconds", type=float, default=5.0)
    clear_parked = commands.add_parser(
        "clear-parked",
        help="clear a parked-arm obstacle record after confirming the spot beside that arm is physically empty",
    )
    clear_parked.add_argument("--side", choices=("left", "right"), required=True, help="arm side to clear")
    return parser


LEVEL_PASS = 0.5
"""Degrees. The IMU passes C6's level check when a level torso reads within this of level, after the trim."""


def _level(link: RobotLink, args: argparse.Namespace, out: Any) -> int:
    """Average status gravity for --seconds with the torso set level and print the imu_trim that levels it (TKS-6)."""
    if not (math.isfinite(args.seconds) and args.seconds > 0.0):
        print("refused: --seconds must be a finite number above 0", file=out)
        return 1
    samples, trim = [], (0.0, 0.0)
    end = time.monotonic() + args.seconds
    while not samples or time.monotonic() < end:
        status = link.call("status")
        if "imu_age_ms" in status:
            age = status["imu_age_ms"]
            age_ok = (
                isinstance(age, (int, float))
                and not isinstance(age, bool)
                and math.isfinite(age)
                and 0.0 <= age <= LIMITS.imu_timeout * 1000.0
            )
        else:
            age_ok = True
        fresh = status.get("gravity") is not None and age_ok
        if fresh:
            trim = tuple(status.get("imu_trim") or (0.0, 0.0))
            samples.append(status["gravity"])
        elif time.monotonic() >= end:
            if samples:
                break
            print(
                "refused: no fresh IMU reading in status. Check the bridge (imu_hz and imu_age_ms in status)",
                file=out,
            )
            return 1
        link.pause(POLL_PAUSE)
    mean = tuple(sum(axis) / len(samples) for axis in zip(*samples, strict=True))
    if not all(math.isfinite(v) for v in mean) or math.hypot(*mean) < 0.5:
        # A zero reading divided by zero, and a NaN one read as level and printed a NaN trim (Neon review 2026-12-02)
        print(f"refused: the IMU's gravity reads {mean}, which has no direction. Check the bridge", file=out)
        return 1
    off = math.degrees(math.acos(max(-1.0, min(1.0, -mean[2] / math.sqrt(sum(v * v for v in mean))))))
    pitch, roll = level_trim(mean, trim)
    verdict = "PASS" if off < LEVEL_PASS else f"FAIL (over {LEVEL_PASS:g})"
    print(f"the level torso reads {off:.2f} degrees off level over {len(samples)} readings: {verdict}", file=out)
    if max(abs(pitch), abs(roll)) > LIMITS.imu_trim_max:  # the daemon would refuse it (CRC-5)
        print(f"over {LIMITS.imu_trim_max:g} degrees: reseat the board in its carrier T07 and run level-imu again", file=out)
        return 1
    print(f"imu_trim: [{round(pitch, 2) + 0.0:.2f}, {round(roll, 2) + 0.0:.2f}]", file=out)  # + 0.0: never "-0.00"
    print("paste that line into config/robot.yaml, restart the daemon and run level-imu again", file=out)
    return 0 if off < LEVEL_PASS else 1


def _status(link: RobotLink, args: argparse.Namespace, out: Any) -> int:
    if not (math.isfinite(args.interval) and 0.0 <= args.interval <= STATUS_INTERVAL_MAX):
        print(f"refused: --interval must be finite and between 0 and {STATUS_INTERVAL_MAX:g} seconds", file=out)
        return 1
    if args.count is not None and args.count <= 0:
        print("refused: --count must be above 0", file=out)
        return 1
    keys = None if args.keys is None else [k.strip() for k in args.keys.split(",") if k.strip()]
    reads = 0
    while True:
        status = link.call("status")
        if keys is not None:
            unknown = sorted(set(keys) - set(status))
            if unknown:
                print(f"unknown status keys: {', '.join(unknown)}. Known: {', '.join(sorted(status))}", file=sys.stderr)
                return 2
            status = {key: status[key] for key in keys}
        text = json.dumps(status, separators=(",", ":")) if args.watch else json.dumps(status, indent=2)
        print(text, file=out, flush=True)
        reads += 1
        if not args.watch or (args.count is not None and reads >= args.count):
            return 0
        time.sleep(args.interval)


def _walk(link: RobotLink, args: argparse.Namespace, out: Any) -> int:
    for flag, value in (
        ("--forward", args.forward),
        ("--sideways", args.sideways),
        ("--turn", args.turn),
        ("--seconds", args.seconds),
    ):
        if not math.isfinite(value):
            print(f"refused: {flag} must be a finite number", file=out)
            return 1
    if args.seconds < 0.0:
        print("refused: --seconds must be >= 0", file=out)
        return 1
    velocity = {"forward": args.forward, "sideways": args.sideways, "turn": args.turn}
    if args.seconds > 0.0 and any(velocity.values()) and math.hypot(*velocity.values()) < MIN_COMMAND:
        print(f"refused: velocity magnitude must be at least {MIN_COMMAND:g} (m/s or rad/s) to step", file=out)
        return 1
    reply = link.call("walk")
    if not reply["ok"]:
        print(f"refused: {reply['reason']}", file=out)
        return 1
    if args.seconds <= 0.0 or not any(velocity.values()):
        print(
            "walking with no velocity: it takes the stand hold again after 1 s. Give --forward, --sideways or --turn "
            "with --seconds to drive",
            file=out,
        )
        return 0
    applied: dict[str, Any] = {}
    end = time.monotonic() + args.seconds
    try:
        while not applied or time.monotonic() < end:
            applied = link.call("set_velocity", **velocity)
            if not applied["ok"]:
                print(f"stopped: {applied['reason']}", file=out)
                return 1
            remaining = end - time.monotonic()
            if remaining <= 0.0:
                break
            time.sleep(min(WALK_REFRESH, remaining))
    finally:
        try:
            link.call("set_velocity")  # zero: the loop takes the stand hold once both feet are down
        except RuntimeError:
            pass  # the daemon's velocity hold lapses on its own within 0.5 s
    print(f"walked {args.seconds:g} s at {applied.get('applied')}; it takes the stand hold again after 1 s", file=out)
    return 0


def _sudo_write(path: Path, text: str) -> bool:
    """Write `text` to `path` as root. sudo asks for the password at this terminal every time (-k: a password cached
    by an earlier sudo there does not count); without one it fails. The file is written beside `path` and renamed
    into place, so the daemon never reads it half written (Neon review 2026-12-02, M1)."""
    write = 'cat > "$1.tmp" && mv -f "$1.tmp" "$1"'
    argv = ["sudo", "-k", "sh", "-c", write, "sh", str(path)]
    return subprocess.run(argv, input=text, text=True, stdout=subprocess.DEVNULL).returncode == 0


def _arm_walk(link: RobotLink, args: argparse.Namespace, out: Any) -> int:
    most = LIMITS.walk_arm_max_minutes
    if not 0.0 <= args.minutes <= most:
        print(f"refused: arm walking for 0 to {most:g} minutes; 0 disarms", file=out)
        return 1
    if args.minutes == 0.0:
        link.call("disarm_walk")
        print("disarmed: walking on legs is refused", file=out)
        return 0
    if not _sudo_write(WALK_ARMING, f"{time.time() + 60.0 * args.minutes!r}\n"):
        print(f"refused: sudo did not write {WALK_ARMING}: it needs the robot's sudo password at this terminal", file=out)
        return 1
    status = link.call("status")
    if status.get("walk_armed_until") is None:
        print(f"refused: the daemon does not take the arming: {status.get('walk_not_armed')}", file=out)
        return 1
    print(f"walking on legs armed for {args.minutes:g} min. Keep the robot in the hoist; arm-walk --minutes 0 ends it", file=out)
    return 0


def _run(link: RobotLink, args: argparse.Namespace, out: Any) -> int:
    if args.command == "status":
        return _status(link, args, out)
    if args.command == "stop":
        reply = link.call("stop")
        ok = isinstance(reply, dict) and bool(reply.get("ok"))
        print("stopped: every actuator is damped" if ok else f"the daemon did not confirm the stop: {reply}", file=out)
        return 0 if ok else 1
    if args.command == "level-imu":
        return _level(link, args, out)
    if args.command == "arm-walk":
        return _arm_walk(link, args, out)
    if args.command == "clear-parked":
        reply = link.call("set_parked", side=args.side, spot=None)
        if not isinstance(reply, dict) or not reply.get("ok"):
            reason = reply.get("reason") if isinstance(reply, dict) else reply
            print(f"refused: {reason}", file=out)
            return 1
        print(f"cleared parked record for the {args.side} arm", file=out)
        return 0
    if args.command == "stand":
        reply = link.call("stand")
        if not reply["ok"] and reply["reason"].startswith(WAKING):
            time.sleep(0.2)  # actuators re-armed after a power-clear answer a little late
            reply = link.call("stand")
        print("standing" if reply["ok"] else f"refused: {reply['reason']}", file=out)
        return 0 if reply["ok"] else 1
    return _walk(link, args, out)


def main(argv: list[str] | None = None, out: Any = None) -> int:
    args = build_parser().parse_args(argv)
    out = sys.stdout if out is None else out
    try:
        link = TcpLink(args.host, args.port)
    except DaemonNotAnswering as error:
        print(f"{error}. Is the daemon running? (sudo systemctl start tk1-daemon)", file=sys.stderr)
        return 2
    try:
        return _run(link, args, out)
    except DaemonNotAnswering as error:
        print(str(error), file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(f"the daemon answered with an error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        link.close()


if __name__ == "__main__":
    raise SystemExit(main())
