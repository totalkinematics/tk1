"""Line renders of the robot and its subassemblies for the build guide. Writes docs/img/*.png and docs/img/renders.json.

Usage: uv run python -m tools.renders
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
from collections.abc import Iterable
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
    "fixtures": ("A", "H", "L", "P", "T"),
}
_COMMON_SOURCES: tuple[str, ...] = (
    "cad/assembly.py",
    "cad/c3.py",
    "cad/lib/build.py",
    "cad/lib/hardware.py",
    "cad/lib/part.py",
    "cad/lib/render.py",
    "cad/lib/sheet.py",
    "cad/lib/vendor.py",
    "spec/actuators.py",
    "spec/kinematics.py",
    "spec/robot.py",
)
_JOB_SOURCES: dict[str, tuple[str, ...]] = {
    "robot": (
        *_COMMON_SOURCES,
        "cad/waist.py",
        "cad/torso.py",
        "cad/leg.py",
        "cad/arm.py",
        "cad/head.py",
        "cad/phone.py",
        "tools/renders.py",
    ),
    "leg": (*_COMMON_SOURCES, "cad/waist.py", "cad/leg.py", "tools/renders.py"),
    "torso": (
        *_COMMON_SOURCES,
        "cad/waist.py",
        "cad/torso.py",
        "cad/leg.py",
        "cad/head.py",
        "cad/phone.py",
        "tools/renders.py",
    ),
    "arm": (*_COMMON_SOURCES, "cad/torso.py", "cad/arm.py", "tools/renders.py"),
    "head": (*_COMMON_SOURCES, "cad/torso.py", "cad/head.py", "cad/phone.py", "tools/renders.py"),
    "robot_step": (
        *_COMMON_SOURCES,
        "cad/waist.py",
        "cad/torso.py",
        "cad/leg.py",
        "cad/arm.py",
        "cad/head.py",
        "cad/phone.py",
        "tools/renders.py",
    ),
    "fixtures": (
        *_COMMON_SOURCES,
        "cad/waist.py",
        "cad/torso.py",
        "cad/leg.py",
        "cad/arm.py",
        "cad/head.py",
        "cad/phone.py",
        "tools/fixtures.py",
    ),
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
    """Deterministic digest manifest binding every docs/img/*.png render (including fixtures.png) to its pose, views,
    input STEP files, and non-STEP CAD/render source modules (OPUS-R4-3, NEON-R5-6)."""
    step_files = sorted(STEP_DIR.glob("*.step"))
    step_hashes = {p.name: _step_digest(p) for p in step_files}
    source_cache: dict[str, str] = {}

    def source_hashes(paths: tuple[str, ...]) -> dict[str, str]:
        out: dict[str, str] = {}
        for rel in sorted(set(paths)):
            if rel not in source_cache:
                source_cache[rel] = _file_digest(REPO / rel)
            out[rel] = source_cache[rel]
        return out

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
            "sources": source_hashes(_JOB_SOURCES[name]),
            "png_sha256": _file_digest(png_path) if png_path.exists() else None,
        }
    fixtures_png = OUT / "fixtures.png"
    renders["fixtures"] = {
        "views": ["iso", "front", "left"],
        "tile": 700,
        "pose": {k: round(float(v), 6) for k, v in sorted(check.default_pose().items())},
        "steps": {fname: digest for fname, digest in step_hashes.items() if fname.startswith(_JOB_PREFIXES["fixtures"])},
        "sources": source_hashes(_JOB_SOURCES["fixtures"]),
        "png_sha256": _file_digest(fixtures_png) if fixtures_png.exists() else None,
    }
    return {"renders": renders}


def write_manifest(only_jobs: Iterable[str] | None = None) -> Path:
    """Write docs/img/renders.json; when `only_jobs` is given, validate every requested job name and update ONLY those
    job entries (writing only those entries when no manifest exists yet) so regenerating renders.py PNGs never launders
    stale or un-rendered fixtures.png (and vice versa; CARBON-R7-4, NEON-R8-2, NEON-R9-1)."""
    fresh = compute_manifest()["renders"]
    assert isinstance(fresh, dict)
    if only_jobs is None:
        merged = fresh
    else:
        if isinstance(only_jobs, (str, bytes)):
            raise TypeError(f"only_jobs must be an iterable of job names, not {type(only_jobs).__name__}")
        requested = set(only_jobs)
        unknown = requested - set(fresh)
        if unknown:
            raise ValueError(f"unknown render job(s): {sorted(unknown)}")
        existing = json.loads(MANIFEST.read_text()).get("renders", {}) if MANIFEST.exists() else {}
        merged = dict(existing)
        for job in requested:
            merged[job] = fresh[job]
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_name(f"{MANIFEST.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps({"renders": merged}, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, MANIFEST)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return MANIFEST


def main() -> int:
    rendered: list[str] = []
    for name, links, views, pose, tile in jobs():
        shape = assembly.compound(pose, links=links)
        print(contact_sheet(shape, OUT / f"{name}.png", views, tile))
        rendered.append(name)
    write_manifest(only_jobs=rendered)
    print(MANIFEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
