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


def test_the_generators_feed_the_usb_hub_from_its_own_fused_converter_on_the_12_v_rail() -> None:
    """Batch 3's mutation run: with the hub's supply relabelled 'the power board' in tools/wiring.py, the only test
    that failed was the one comparing the committed diagram with its generator, and regenerating the diagram passes
    that. This reads what the two generators hold: the diagram's boxes and wires, and the cut list's leads."""
    from tools import harness, wiring

    drawn = wiring.diagram()

    def box(start: str) -> tuple[str, tuple]:
        (title,) = [name for name in drawn.boxes if name.startswith(start)]
        return title, drawn.boxes[title]

    def touches(shape: tuple, point: tuple[float, float]) -> bool:
        x, y, w, h, _ = shape
        return x <= point[0] <= x + w and y <= point[1] <= y + h

    def on(point: tuple[float, float], points: list[tuple[float, float]]) -> bool:
        return any(
            min(a[0], b[0]) <= point[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= point[1] <= max(a[1], b[1])
            and (b[0] - a[0]) * (point[1] - a[1]) == (b[1] - a[1]) * (point[0] - a[0])
            for a, b in zip(points, points[1:], strict=False)
        )

    power = [wire for wire in drawn.wires if wire[1] == wiring.POWER]

    def ends_on(shape: tuple) -> list[tuple]:
        return [wire for wire in power if touches(shape, wire[0][0]) or touches(shape, wire[0][-1])]

    hub_title, hub = box("7-port USB hub")
    converter_title, converter = box("12 V to 5 V converter")
    rail_title, rail = box("24 V to 12 V converter")
    board_title, board = box("RobStride power board")
    assert hub_title == "7-port USB hub, 5 V from its own converter" and "power board" not in hub_title
    assert converter_title == "12 V to 5 V converter, 3 A"
    assert converter[4] == ("12 V rail, 3 A fuse: feeds the USB hub only",)
    assert "5 V out (2 A): the stop chain only" in board[4]

    # two power wires land on the hub's box: its own 5 V, and the servo bus for the servo adapter listed inside it
    servo_title, servo = box("48 V to 12 V servo converter")
    (supply,) = [wire for wire in ends_on(hub) if not touches(servo, wire[0][0])]
    (servo_bus,) = [wire for wire in ends_on(hub) if wire is not supply]
    assert servo_bus[2] == "12 V servo bus"
    assert supply[2] == "5 V" and touches(converter, supply[0][0]), "the hub's 5 V starts at its own converter"
    feeds = [wire for wire in ends_on(converter) if wire is not supply]
    assert len(feeds) == 1 and feeds[0][2] == "3 A fuse", "one feed into the converter, through its own fuse"
    assert not [wire for wire in ends_on(converter) if touches(board, wire[0][0]) or touches(board, wire[0][-1])]

    # follow the feed back along the power wires it joins: it must be the 12 V rail's net, never the board's
    net, grew = [feeds[0]], True
    while grew:
        grew = False
        for wire in power:
            if wire in net or wire is supply:
                continue
            joined = any(on(end, other[0]) for other in net for end in (wire[0][0], wire[0][-1])) or any(
                on(end, wire[0]) for other in net for end in (other[0][0], other[0][-1])
            )
            if joined:
                net.append(wire)
                grew = True
    assert "12 V" in {wire[2] for wire in net}, "the net the feed joins is the one labelled 12 V"
    assert any(touches(rail, end) for wire in net for end in (wire[0][0], wire[0][-1])), f"it comes from the {rail_title}"
    assert not any(touches(board, end) for wire in net for end in (wire[0][0], wire[0][-1])), "not from the power board"

    # the cut list: one lead into the hub, from the converter; one into the converter, from the 12 V rail, fused
    into_hub = [lead[0] for lead in harness.POWER_LEADS if "USB hub's 5 V input" in lead[0]]
    assert into_hub == ["12 V to 5 V converter to the USB hub's 5 V input"]
    into_converter = [lead[0] for lead in harness.POWER_LEADS if " to the 12 V to 5 V converter" in lead[0]]
    assert into_converter == ["24 V to 12 V converter to the 12 V to 5 V converter, through a 3 A fuse holder"]
    out_of_converter = [lead[0] for lead in harness.POWER_LEADS if lead[0].startswith("12 V to 5 V converter to ")]
    assert out_of_converter == into_hub, "it feeds the USB hub only"
    assert not [lead[0] for lead in harness.POWER_LEADS if lead[0].startswith("power board") and "USB hub" in lead[0]]
    assert "3 A" in _items()["hub-psu"]["name"]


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
