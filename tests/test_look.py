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


def test_the_depth_origin_sits_at_the_colour_imager_in_spec_skills_and_sim():
    """Review SN2-4: locate put the depth origin on the head's centre plane, 17.5 to 32.5 mm from the real one, against
    8 mm of jaw clearance. The spec, camera_offset and the sim camera now read one value."""
    import mujoco
    import numpy as np
    import pytest

    from sim.model import build_mjcf, load_inertials
    from skills.vision import camera_offset
    from spec.robot import DIMENSIONS

    assert DIMENSIONS.depth_left >= 0.0175, "at least the datasheet's left imager offset"
    offset = camera_offset("depth")
    assert offset[1] == pytest.approx(DIMENSIONS.depth_left)
    model = mujoco.MjModel.from_xml_string(build_mjcf(load_inertials()))
    assert np.allclose(model.camera("depth").pos, offset, atol=1e-6)


def test_locate_puts_the_image_centre_on_the_depth_cameras_own_axis():
    import pytest

    from skills.vision import Intrinsics, pixel_to_base
    from spec.robot import DIMENSIONS

    intrinsics = Intrinsics.from_fov(640, 480, 58.0)
    point = pixel_to_base(320.0, 240.0, 0.5, intrinsics, "depth", {"neck_pan": 0.0, "neck_tilt": 0.0})
    assert point[1] == pytest.approx(DIMENSIONS.depth_left, abs=1e-9)
