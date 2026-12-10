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


def test_camera_offset_matches_left_eye_for_head_and_rejects_unknown_names() -> None:
    """NEON-R29-4: 'head' is an alias for 'eye_left' (+eye_baseline/2), not 'eye_right' (-eye_baseline/2),
    and unknown camera names raise ValueError instead of silently mapping to 'eye_right'."""
    import numpy as np
    import pytest

    from skills.vision import Intrinsics, base_to_pixel, camera_offset, pixel_to_base
    from spec.robot import DIMENSIONS

    zeros = {"neck_pan": 0.0, "neck_tilt": 0.0}
    intrinsics = Intrinsics.from_fov(640, 480, 62.0)

    head_off = camera_offset("head")
    left_off = camera_offset("eye_left")
    right_off = camera_offset("eye_right")
    assert np.allclose(head_off, left_off, atol=1e-12)
    assert head_off[1] == pytest.approx(DIMENSIONS.eye_baseline / 2.0, abs=1e-12)
    assert right_off[1] == pytest.approx(-DIMENSIONS.eye_baseline / 2.0, abs=1e-12)
    assert np.allclose(head_off - right_off, [0.0, DIMENSIONS.eye_baseline, 0.0], atol=1e-12)

    p_head = pixel_to_base(320.0, 240.0, 1.0, intrinsics, "head", zeros)
    p_left = pixel_to_base(320.0, 240.0, 1.0, intrinsics, "eye_left", zeros)
    p_right = pixel_to_base(320.0, 240.0, 1.0, intrinsics, "eye_right", zeros)
    assert np.allclose(p_head, p_left, atol=1e-12)
    assert np.allclose(p_head - p_right, [0.0, DIMENSIONS.eye_baseline, 0.0], atol=1e-12)
    assert base_to_pixel(p_head, intrinsics, "head", zeros) == pytest.approx((320.0, 240.0), abs=1e-9)
    assert base_to_pixel(p_left, intrinsics, "head", zeros) == pytest.approx((320.0, 240.0), abs=1e-9)

    for unknown in ("phone_rear", "left_wrist", "right_wrist", "rear", ""):
        with pytest.raises(ValueError, match="unknown head camera"):
            camera_offset(unknown)
        with pytest.raises(ValueError, match="unknown head camera"):
            pixel_to_base(320.0, 240.0, 1.0, intrinsics, unknown, zeros)
        with pytest.raises(ValueError, match="unknown head camera"):
            base_to_pixel(p_left, intrinsics, unknown, zeros)

