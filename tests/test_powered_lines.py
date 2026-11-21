"""Every BOM line that carries current on the robot is drawn, wired and placed (Fable R4, power, missing entirely).

At 200e578 a fixed list of six names was looked up in the wiring diagram. Nothing read the BOM, so a powered line with
no box, no lead and no place still passed: the stop delay relay had no box, the USB hub hung on the stop chain's 5 V
(R4-PW-5), and the four wires from the BNO085 to the SuperMini were in no list. Here the BOM says, line by line, under
which name it is wired (`wired:` in bom/items.yaml), and the three documents are held to it.
"""

from __future__ import annotations

import re

import yaml

from tools import bom

ELECTRICAL = {"power", "compute", "sensors", "grasping"}
"""Categories whose lines must say `wired: <name>` or `wired: no`. Actuators are counted joint by joint elsewhere."""
AWAITING_A_PLACE = {"servo-psu", "servo-feed", "pack-fuse", "stop-delay-relay", "hub-psu", "phone-power", "speakerphone"}
"""Powered lines `cad/torso.py` does not place yet (R3-PW-1, still open): docs/build.md's tray step names each and says
so. When the CAD places one, its line gains a `covers:` entry, this test fails, and the name leaves both lists."""


def _items() -> dict[str, dict]:
    return {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}


def _powered() -> dict[str, dict]:
    return {key: item for key, item in _items().items() if item["category"] in ELECTRICAL and item.get("wired")}


def _flat(text: str) -> str:
    return " ".join(text.lower().split())


def _assembly() -> str:
    text = (bom.REPO / "docs" / "build.md").read_text()
    start = text.index("## 6. Assembly")
    return _flat(text[start : text.index("\n## ", start + 1)])


def test_every_electrical_line_says_whether_it_is_wired_on_the_robot() -> None:
    undecided = [key for key, item in _items().items() if item["category"] in ELECTRICAL and "wired" not in item]
    assert not undecided, f"bom/items.yaml: say `wired: <name>` or `wired: no` on {undecided}"
    for key, item in _items().items():
        if "wired" in item:
            assert item["wired"] is False or (isinstance(item["wired"], str) and item["wired"].strip()), key
    assert len(_powered()) >= 25, "the powered lines went missing from the BOM"


def test_every_powered_line_is_in_the_wiring_diagram() -> None:
    svg = _flat(re.sub(r"<[^>]+>", " ", (bom.REPO / "docs" / "img" / "wiring.svg").read_text()))
    missing = {key: item["wired"] for key, item in _powered().items() if item["wired"].lower() not in svg}
    assert not missing, f"docs/img/wiring.svg does not draw {missing}: add it in tools/wiring.py"


def test_every_powered_line_has_a_lead_in_the_cut_list() -> None:
    harness = _flat((bom.REPO / "docs" / "harness.md").read_text())
    missing = {key: item["wired"] for key, item in _powered().items() if item["wired"].lower() not in harness}
    assert not missing, f"docs/harness.md has no lead for {missing}: add it in tools/harness.py"


def test_every_powered_line_is_placed_in_the_cad_or_named_as_waiting_for_a_place() -> None:
    steps = _assembly()
    powered = _powered()
    for key, item in powered.items():
        assert item["wired"].lower() in steps, f"docs/build.md section 6 never fits the {item['wired']} ({key})"
    unplaced = {key for key, item in powered.items() if not item["covers"]}
    assert AWAITING_A_PLACE <= unplaced, f"now in the CAD, drop from AWAITING_A_PLACE: {AWAITING_A_PLACE - unplaced}"
    sentence = steps[steps.index("have no place in `cad/torso.py` yet") :].split("settle their places")[0]
    for key in AWAITING_A_PLACE:
        assert powered[key]["wired"].lower() in sentence, f"the tray step does not say the {key} has no place yet"
    # What has no CAD component and is not waiting for one is fitted to something that has: say what.
    rides_on = {
        "pack-alarms": "a pack alarm on each balance lead",
        "dump-fuse": "the 3 a fuse holder in its lead",
        "thermal-cutoff": "strap both st-22 cutoffs to its body, cutoff 1",
        "esp32": "supermini in the second pocket",
        "wrist-cam": "wrist camera mount and camera",
    }
    assert unplaced - AWAITING_A_PLACE == set(rides_on), sorted(unplaced - AWAITING_A_PLACE)
    for key, phrase in rides_on.items():
        assert phrase in steps, f"docs/build.md section 6 does not say where the {key} goes"


def test_the_usb_hub_is_off_the_stop_chains_5_v() -> None:
    """R4-PW-5: a shorted VBUS in a wrist camera lead must not brown out the relay that holds motor power on."""
    from tools import harness

    board_5v = [lead for lead in harness.POWER_LEADS if lead[0].startswith("power board 5 V output")]
    assert len(board_5v) == 1 and "USB hub" not in board_5v[0][0], board_5v
    assert "RC receiver" in board_5v[0][0] and "stop delay relay" in board_5v[0][0]
    hub = [lead for lead in harness.POWER_LEADS if "to the USB hub's 5 V input" in lead[0]]
    assert len(hub) == 1 and hub[0][0].startswith("12 V to 5 V converter")
    feed = [lead for lead in harness.POWER_LEADS if lead[0].endswith("to the 12 V to 5 V converter, through a 3 A fuse holder")]
    assert len(feed) == 1 and feed[0][0].startswith("24 V to 12 V converter")
    svg = (bom.REPO / "docs" / "img" / "wiring.svg").read_text()
    assert "5 V out (2 A): the stop chain only" in svg and "5 V input from the power board" not in svg
    item = _items()["hub-psu"]
    assert item["order"] == 2 and "3 A" in item["name"]


def test_the_bridge_inputs_have_external_pull_ups_and_capacitors() -> None:
    """R4-PW-2, R4-SN-9: 3.3 kohm to 3V3 and 100 nF to GND on GPIO 4 and GPIO 6, bought, listed and drawn."""
    from tools import harness

    name = _items()["bridge-bench"]["name"]
    assert "3.3 kohm" in name and "two 100 nF ceramic capacitors" in name
    rows = [lead for lead in harness.POWER_LEADS if lead[0].startswith("IMU bridge pull-ups")]
    assert len(rows) == 1
    for part in ("3.3 kohm", "GPIO 4", "GPIO 6", "100 nF", "3V3", "GND"):
        assert part in rows[0][0], part
    assert "C3b" in rows[0][3] and "stay" in rows[0][3]
    assert "3.3 kohm to 3V3 and 100 nF to GND" in (bom.REPO / "docs" / "img" / "wiring.svg").read_text()
    wires = [lead for lead in harness.POWER_LEADS if lead[0].startswith("IMU bridge: BNO085 to the SuperMini")]
    assert len(wires) == 1 and "GPIO 8" in wires[0][0] and "GPIO 9" in wires[0][0], "R4-SN: the four I2C wires"
    for run in harness.other_runs() if bom.COMPONENTS_CSV.exists() else ():
        assert "DuPont at the bridge" not in run[3], "the robot's bridge leads are soldered at C6, not on jumpers"
