"""The robot's name is written tk1 wherever a person reads it. TK1 stays in identifiers (TK1_SIM, ios/TK1Face)."""

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TEXT = {".md", ".py", ".yaml", ".yml", ".toml", ".service", ".swift", ".ino", ".svg", ".txt", ".csv", ".xml", ".plist"}
NAME = re.compile(r"\bTK1\b")
ALLOWED = {
    ("ios/TK1Face/RobotLink.swift", 'NWListener.Service(name: "TK1 face"'),  # the Bonjour instance the phone advertises
}


def test_the_robot_is_written_tk1_in_prose() -> None:
    files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split("\n")
    found = [
        f"{name}:{number}: {line.strip()[:120]}"
        for name in files
        if Path(name).suffix in TEXT and name != "tests/test_name_case.py" and (REPO / name).is_file()
        for number, line in enumerate((REPO / name).read_text(errors="replace").splitlines(), 1)
        if NAME.search(line) and not any(name == path and part in line for path, part in ALLOWED)
    ]
    assert not found, "write the robot's name tk1 in prose; identifiers such as TK1_SIM stay:\n" + "\n".join(found)
