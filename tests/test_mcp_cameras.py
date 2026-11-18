"""A camera that will not open fails only the tools that need it: stop, status and the head keep working."""

from __future__ import annotations

import pytest

from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from spec.robot import STAND


@pytest.mark.slow
def test_a_camera_that_will_not_open_fails_only_the_tools_that_need_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp_server import server
    from skills import vision

    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)

    def broken():
        raise RuntimeError("no RealSense on the bus")

    monkeypatch.setattr(server, "TcpLink", lambda: SteppingLink(daemon))
    monkeypatch.setattr(vision, "RealCameras", broken)
    monkeypatch.setattr(server, "_robot", None)
    monkeypatch.delenv("TK1_SIM", raising=False)
    try:
        robot = server.robot()
        assert robot.status()["body"] == "stand"
        assert robot.stand().ok
        assert robot.point_head(0.0, 10.0).ok
        with pytest.raises(vision.CameraUnavailable, match="no RealSense"):
            robot.look("depth")
        located = robot.locate(320.0, 240.0)
        assert not located.ok and "no RealSense" in located.detail
        assert robot.stop().ok, "stop must never depend on a camera"
    finally:
        daemon.stop()
