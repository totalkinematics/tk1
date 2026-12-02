"""What the 2026-12-02 Gemini 4 Neon review found in the phone link and the TK1Face app (C14, M12)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

IOS = Path(__file__).resolve().parent.parent / "ios" / "TK1Face"


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("xcrun") is None, reason="needs Xcode's swiftc")
def test_a_reply_with_a_number_that_is_not_finite_is_refused_not_a_crash(tmp_path: Path) -> None:  # C14
    """JSONSerialization raises an Objective-C exception on NaN or infinity, which try? does not catch: the app died
    ('Invalid number value (NaN) in JSON write') mid-walk, and a reply that failed otherwise was never sent."""
    main = tmp_path / "main.swift"
    main.write_text(
        "import Foundation\n"
        'let replies: [[String: Any]] = [["id": 7, "ok": true, "age": Double.nan],\n'
        '    ["id": 8, "ok": true, "transform": [Float(1), Float.infinity]], ["id": 9, "ok": true, "age": 0.01]]\n'
        "for (n, reply) in replies.enumerated() { FileHandle.standardOutput.write(Wire.line(reply, id: 7 + n)) }\n"
    )
    program = tmp_path / "wire"
    built = subprocess.run(
        ["xcrun", "swiftc", "-o", str(program), str(IOS / "Wire.swift"), str(main)], capture_output=True, timeout=600
    )
    assert built.returncode == 0, built.stderr.decode()[-2000:]
    ran = subprocess.run([str(program)], capture_output=True, timeout=60)
    assert ran.returncode == 0, ran.stderr.decode()[-2000:]
    lines = [json.loads(line) for line in ran.stdout.decode().splitlines()]
    assert [line["id"] for line in lines] == [7, 8, 9]
    assert [line["ok"] for line in lines] == [False, False, True]
    assert "not finite" in lines[0]["reason"] and lines[2]["age"] == 0.01


def test_every_reply_the_app_sends_goes_through_wire() -> None:  # C14
    source = "\n".join(path.read_text() for path in IOS.glob("*.swift") if path.name != "Wire.swift")
    assert "JSONSerialization.data(withJSONObject" not in source
