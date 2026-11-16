"""Line renders of the robot and its subassemblies for the build guide. Writes docs/img/*.png.

Usage: uv run python -m tools.renders
"""

from __future__ import annotations

import sys
from pathlib import Path

from cad import assembly, check
from cad.lib.render import contact_sheet

OUT = Path(__file__).resolve().parent.parent / "docs" / "img"

LEG = {"left_hip_yaw_link", "left_hip_roll_link", "left_thigh", "left_shin", "left_ankle", "left_foot"}
ARM = {
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_upper_arm",
    "left_forearm",
    "left_hand",
    "left_finger",
}
HEAD = {"neck", "head"}


def main() -> int:
    pose = check.default_pose()
    jobs = [
        ("robot", None, ("iso", "front", "left", "iso_back")),
        ("leg", LEG, ("iso", "left", "front", "back")),
        ("torso", {"base"}, ("iso", "front", "iso_back", "top")),
        ("arm", ARM, ("iso", "front", "left")),
        ("head", HEAD, ("iso", "front", "left")),
    ]
    for name, links, views in jobs:
        shape = assembly.compound(pose, links=links)
        print(contact_sheet(shape, OUT / f"{name}.png", views, 700))
    walking = pose | {
        "left_hip_pitch": -0.6,
        "left_knee": 1.0,
        "left_ankle_pitch": -0.4,
        "right_hip_pitch": 0.15,
        "right_shoulder_pitch": -0.4,
        "left_shoulder_pitch": 0.3,
        "left_elbow": -0.6,
        "right_elbow": -0.6,
    }
    print(contact_sheet(assembly.compound(walking), OUT / "robot_step.png", ("iso",), 900))
    return 0


if __name__ == "__main__":
    sys.exit(main())
