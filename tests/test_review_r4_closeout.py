"""Fable R4, the rows that closed last: text that still described the RealSense's screws as they were before the
washers, and the serial devices ModemManager was free to probe (R4-SN-12).

Each line is read from where its number lives: the screw from cad/head.py, the torque and its citation from
cad/lib/build.py, the rules from config/99-tk1.rules.
"""

from __future__ import annotations

import csv
import inspect
import re

import yaml

from tests.test_review_r4_order2 import _flat, _items, _rows, _section, needs_cad_out
from tools import bom


def _h02_camera_note() -> tuple[str, str]:
    """The note H02 carries about the RealSense, as the CAD writes it, and what it must say."""
    from cad import head

    size, stack = re.fullmatch(r"ISO 4762 (M\d+x\d+) socket head, 12\.9, on (\w+ DIN 125 washers?)", head.D435I_SCREW).groups()
    built = head.head()
    count = next(f.count for f in built.fasteners if f.spec == head.D435I_SCREW)
    shell = next(part for part in built.parts if part.id == "H02")
    (note,) = (n for n in shell.notes if "RealSense" in n)
    return note, f"on {'two' if count == 2 else count} {size} screws, each on {stack}"


def test_h02s_note_names_the_screws_and_washers_the_cad_computes() -> None:
    """The note went to the print vendor and the builder saying 'on two M3 screws' after e17975f put each screw on
    three washers: without them an M3x6 enters 3.5 mm of the 3 mm Intel allows."""
    note, wanted = _h02_camera_note()
    assert wanted in note, note
    assert "three DIN 125 washers" in wanted, "the stack e17975f computed; a change here is a change to the head"


@needs_cad_out
def test_the_committed_parts_list_carries_the_note_the_cad_writes() -> None:
    note, _ = _h02_camera_note()
    with bom.PARTS_CSV.open() as handle:
        row = next(row for row in csv.DictReader(handle) if row["id"] == "H02")
    assert note in row["notes"], "cad/out/parts.csv is stale: rerun python -m cad.export --files"


def test_the_torque_list_gives_intels_figure_for_the_realsense_screws() -> None:
    """Section 4's list is where a builder looks up a torque, and it stopped at the actuators: the camera's 0.4 N.m
    stood only in the head's own paragraph."""
    from cad.lib import build as b

    section = _flat(_section("## 4. Hardware standards"))
    torques = section[section.index("- Torque:") : section.index("- Torques that are not the list's")]
    assert f"{b.D435I_MOUNT[0]} into the RealSense {b.D435I_TORQUE} N·m" in torques
    source = inspect.getsource(b)
    cited = _flat(source[source.index("D435I_MOUNT = ") : source.index("D435I_TORQUE = ")])
    for token in ("337029-017", "revision 023", "Figure 10-9"):
        assert token in cited and token in torques, f"the list cites Intel's datasheet as cad/lib/build.py does: {token}"
    assert f"the low-range driver sets {b.D435I_TORQUE}, {b.EL05_OUTPUT_TORQUE} and 1.2 N·m" in torques
    low, high = (float(v) for v in re.search(r"about ([\d.]+) to ([\d.]+) N·m", _items()["tools"]["name"]).groups())
    assert low <= b.D435I_TORQUE <= high, "the low-range driver the tools line buys holds the figure"


RULES = bom.REPO / "config" / "99-tk1.rules"


def test_modemmanager_is_told_to_ignore_every_serial_device_the_rules_name() -> None:
    """R4-SN-12: both devices are CDC-ACM ports, which ModemManager opens and writes AT commands to after plug-in. On
    the bridge a second reader shows as CRC drops and reopens; on the adapter the probe goes out on the servo bus."""
    rules = [line for line in RULES.read_text().splitlines() if line.strip() and not line.startswith("#")]
    serial = {re.search(r'SYMLINK\+="([\w-]+)"', rule).group(1): rule for rule in rules if 'SUBSYSTEM=="tty"' in rule}
    config = yaml.safe_load((bom.REPO / "config" / "robot.yaml").read_text())
    assert {f"/dev/{name}" for name in serial} == {config["imu_port"], config["servo_port"]}, "one rule per serial port"
    # Each USB device has its own rule beside its tty's, for ModemManager's device check (Neon review 2026-12-02,
    # minor); a rule for any other subsystem needs its own line in this test
    ids = re.compile(r'ATTRS\{idVendor\}=="(\w+)", ATTRS\{idProduct\}=="(\w+)"')
    usb = [rule for rule in rules if 'SUBSYSTEM=="usb"' in rule]
    assert len(serial) + len(usb) == len(rules), "a rule for another subsystem needs its own line in this test"
    assert sorted(ids.search(rule).groups() for rule in usb) == sorted(ids.search(rule).groups() for rule in serial.values())
    for rule in usb:
        assert 'ENV{ID_MM_DEVICE_IGNORE}="1"' in [key.strip() for key in rule.split(",")], rule
    first_plugged = {"tk1-imu": "C3b", "tk1-servos": "C5"}
    rows = _rows()
    for name, rule in serial.items():
        assert 'ENV{ID_MM_DEVICE_IGNORE}="1"' in [key.strip() for key in rule.split(",")], f"{name}: ModemManager may probe it"
        row = rows[first_plugged[name]]
        assert f"`udevadm info /dev/{name}`" in row, f"{first_plugged[name]} does not check {name}"
        assert "`E: ID_MM_DEVICE_IGNORE=1`" in row
        assert len(row.split("|")) == 6, "a pipe inside a cell breaks the table, and the tests that read its columns"
    assert "`mmcli -L` lists no modem" in rows["C3b"].split("|")[4]


@needs_cad_out
def test_the_generated_lists_keep_the_line_endings_cad_export_writes() -> None:
    """cad.export writes these with the csv module, which ends each row CR LF. A text tool that rewrote parts.csv with
    bare newlines turned this batch's one-line change into 57 changed lines (its own mutation runner did, in ff57f1f)."""
    for path in (bom.PARTS_CSV, bom.FASTENERS_CSV, bom.COMPONENTS_CSV):
        data = path.read_bytes()
        assert data.count(b"\n") == data.count(b"\r\n") > 0, f"{path.name}: rerun python -m cad.export --files"
