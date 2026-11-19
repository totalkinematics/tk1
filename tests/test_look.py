"""A bare look() shows the camera whose pixels locate reads (review finding S2). The eyes sit level and the depth
camera is pitched 25 degrees down, so the same pixel from the default eye photo landed about 40 cm away."""

from __future__ import annotations

import inspect

from skills.robot import Robot


def test_look_defaults_to_the_depth_camera():
    from mcp_server import server

    tool = getattr(server.look, "fn", server.look)
    assert inspect.signature(tool).parameters["camera"].default == "depth"
    assert inspect.signature(Robot.look).parameters["camera"].default == "depth"


def test_the_instructions_tie_locate_to_the_depth_photo():
    from mcp_server import server

    tool = getattr(server.look, "fn", server.look)
    assert "'depth' photo only" in (tool.__doc__ or "")
    assert "depth camera" in (server.server.instructions or "")
