"""Line renders of the robot and its subassemblies for the build guide. Writes docs/img/*.png and docs/img/renders.json.

Usage: uv run python -m tools.renders
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from cad import assembly, check
from cad.lib.render import contact_sheet

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "docs" / "img"
MANIFEST = OUT / "renders.json"
STEP_DIR = REPO / "cad" / "out" / "step"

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

_JOB_PREFIXES: dict[str, tuple[str, ...]] = {
    "robot": ("A", "H", "L", "P", "T"),
    "leg": ("L",),
    "torso": ("P", "T"),
    "arm": ("A",),
    "head": ("H",),
    "robot_step": ("A", "H", "L", "P", "T"),
}
_STEP_HEADER_RE = re.compile(rb"FILE_NAME\([^;]*;")


def jobs() -> list[tuple[str, set[str] | None, tuple[str, ...], dict[str, float], int]]:
    pose = check.default_pose()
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
    return [
        ("robot", None, ("iso", "front", "left", "iso_back"), pose, 700),
        ("leg", LEG, ("iso", "left", "front", "back"), pose, 700),
        ("torso", {"base"}, ("iso", "front", "iso_back", "top"), pose, 700),
        ("arm", ARM, ("iso", "front", "left"), pose, 700),
        ("head", HEAD, ("iso", "front", "left"), pose, 700),
        ("robot_step", None, ("iso",), walking, 900),
    ]


def _step_digest(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    normalized = _STEP_HEADER_RE.sub(b"FILE_NAME();", data, count=1)
    return hashlib.sha256(normalized).hexdigest()


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_manifest() -> dict[str, object]:
    """Deterministic digest manifest binding every docs/img/*.png render to its pose, views, and input STEP files
    (OPUS-R4-3)."""
    step_files = sorted(STEP_DIR.glob("*.step"))
    step_hashes = {p.name: _step_digest(p) for p in step_files}
    renders: dict[str, object] = {}
    for name, _links, views, pose, tile in jobs():
        prefixes = _JOB_PREFIXES[name]
        inputs = {fname: digest for fname, digest in step_hashes.items() if fname.startswith(prefixes)}
        png_path = OUT / f"{name}.png"
        renders[name] = {
            "views": list(views),
            "tile": tile,
            "pose": {k: round(float(v), 6) for k, v in sorted(pose.items())},
            "steps": inputs,
            "png_sha256": _file_digest(png_path) if png_path.exists() else None,
        }
    return {"renders": renders}


def main() -> int:
    for name, links, views, pose, tile in jobs():
        shape = assembly.compound(pose, links=links)
        print(contact_sheet(shape, OUT / f"{name}.png", views, tile))
    MANIFEST.write_text(json.dumps(compute_manifest(), indent=2, sort_keys=True) + "\n")
    print(MANIFEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
