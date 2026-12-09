"""Minor findings of the 2026-12-02 Gemini 4 Neon review in skills/: the floor band's near edge with the head panned
within its tolerance, and speech without aplay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from skills import speech
from skills.robot import HEAD_TOLERANCE, OBSTACLE_DISTANCE, SWEPT_HALF_WIDTH, WATCH_TILT, watch_near
from skills.vision import Intrinsics, base_to_pixel
from spec.robot import DIMENSIONS


@pytest.mark.parametrize("fov", [39.5, 42.5, 45.5])
def test_the_floor_band_is_in_view_with_the_head_anywhere_within_its_tolerance(fov: float) -> None:
    """watch_near allowed for the tilt's tolerance but not the pan's: with the pan 0.02 rad off, which _look_from leaves
    alone, a corner of the lane fell on row 482.6 of 480 and walk_to refused, 'the floor ahead is out of view'."""
    intrinsics = Intrinsics.from_fov(640, 480, fov)
    near = watch_near(intrinsics)
    toe = DIMENSIONS.foot_toe
    for pan in (-HEAD_TOLERANCE + 0.001, 0.0, HEAD_TOLERANCE - 0.001):
        for tilt in (WATCH_TILT - HEAD_TOLERANCE + 0.001, WATCH_TILT):
            for x in (near, toe + OBSTACLE_DISTANCE):
                for y in (-SWEPT_HALF_WIDTH, SWEPT_HALF_WIDTH):
                    corner = np.array([x, y, -DIMENSIONS.working_height])
                    pixel = base_to_pixel(corner, intrinsics, "depth", {"neck_pan": pan, "neck_tilt": tilt})
                    assert pixel is not None and 0 <= pixel[0] < 640 and 0 <= pixel[1] < 480, (pan, tilt, x, y, pixel)
    assert 0.22 < near < 0.3, near


def test_say_does_without_piper_when_aplay_is_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Piper writes a WAV that aplay plays; with piper installed and aplay not, say raised FileNotFoundError instead of
    speaking with espeak-ng."""
    voice = tmp_path / "voice.onnx"
    voice.write_bytes(b"")
    (tmp_path / "voice.onnx.json").write_text("{}")
    monkeypatch.setattr(speech, "PIPER_VOICE", voice)
    monkeypatch.setattr(speech.shutil, "which", lambda name: None if name == "aplay" else f"/usr/bin/{name}")
    ran: list[str] = []

    class _FakePopen:
        def __init__(self, command, **_):
            ran.append(command[0])
            self.pid = 999999
            self.returncode = 0

        def communicate(self, input=None, timeout=None):
            return (b"", b"")

    monkeypatch.setattr(speech.subprocess, "Popen", _FakePopen)
    assert speech.say("hello") == "espeak-ng"
    assert "aplay" not in ran and "piper" not in ran


def test_say_refuses_what_it_cannot_speak_within_its_time() -> None:
    """Only the MCP tool's schema held say to SAY_MAX; any other caller ran into the 60 s timeout (Neon re-check
    2026-12-02, tk1-skills-3 F5)."""
    with pytest.raises(ValueError, match="at most"):
        speech.say("a" * (speech.SAY_MAX + 1))
