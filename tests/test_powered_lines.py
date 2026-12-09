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
PLACED_IN_BATCH_5 = {"servo-psu", "servo-feed", "pack-fuse", "stop-delay-relay", "hub-psu", "phone-power", "speakerphone"}
"""The seven powered lines that were bought and wired with no place in `cad/torso.py` (R3-PW-1, R4-PW-5), so P04, T04
and T05 could not be cut. Each now covers a component with a place and a mass."""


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


def test_every_powered_line_is_placed_in_the_cad() -> None:
    steps = _assembly()
    powered = _powered()
    for key, item in powered.items():
        assert item["wired"].lower() in steps, f"docs/build.md section 6 never fits the {item['wired']} ({key})"
    assert "no place in `cad/torso.py`" not in steps, "the tray step still says parts wait for a place"
    components = bom._components()
    for key in PLACED_IN_BATCH_5:
        assert powered[key]["covers"], f"{key} covers no CAD component: place it in cad/torso.py"
        for name in powered[key]["covers"]:
            assert components.get(name) == 1, f"{key}: no component named {name!r} in cad/out/components.csv"
    # What has no CAD component is fitted to something that has: say what.
    unplaced = {key for key, item in powered.items() if not item["covers"]}
    rides_on = {
        "pack-alarms": "a pack alarm on each balance lead",
        "dump-fuse": "the 3 a fuse holder in its lead",
        "thermal-cutoff": "strap both st-22 cutoffs to its body, cutoff 1",
        "esp32": "supermini in the second pocket",
        "wrist-cam": "wrist camera mount and camera",
        "power-wiring": "xt90-s key socket",
    }
    assert unplaced == set(rides_on), sorted(unplaced ^ set(rides_on))
    for key, phrase in rides_on.items():
        assert phrase in steps, f"docs/build.md section 6 does not say where the {key} goes"


def test_the_placed_powered_parts_stand_where_the_build_says_clear_of_everything() -> None:
    """Each of batch 5's parts touches only what carries it, and the converters lie under the PC's straps."""
    import pytest

    cadquery = pytest.importorskip("cadquery")
    del cadquery
    from cad import assembly, torso
    from spec.kinematics import BASE

    items = {i.label.split(" (")[0]: i for i in assembly.placed_items() if i.link == BASE}
    carried_by = {
        "servo converter": ("T06",),
        "stop delay relay": ("T01",),
        "servo fuse holder": ("T04",),
        "hub converter": ("T05", "servo adapter"),
        "servo adapter": ("hub converter",),
        "PD module": ("T05",),
        "speakerphone": ("mini PC",),
    }
    for key, carriers in carried_by.items():
        mine = items[key].clash_solid
        hits = [name for name, other in items.items() if name != key and mine.distance(other.clash_solid) <= 0.0]
        assert all(hit.startswith(carriers) for hit in hits), f"{key} meets {hits}"
    box = items["stop delay relay"].clash_solid.BoundingBox()
    assert box.ymax == pytest.approx(torso.WEB_IN - torso.STANDOFF), "the relay's carrier stands on the LEFT pan"
    holes = {(x, z) for x, z in torso.RESISTOR_HOLES}
    assert all(box.xmin < x < box.xmax and box.zmin < z < box.zmax for x, z in holes), "over the pan's four spare holes"
    converter = items["servo converter"].clash_solid.BoundingBox()
    assert converter.xmin == pytest.approx(-torso.HALF_DEPTH + torso.STANDOFF), "on standoffs off T06's inner face"
    assert all(converter.ymin < y < converter.ymax and converter.zmin < z < converter.zmax for y, z in torso.servo_psu_holes())
    for key in ("hub converter", "PD module"):
        brick = items[key].clash_solid.BoundingBox()
        assert brick.xlen <= torso.BRICK[0] + 1e-6 and brick.ylen <= torso.BRICK[1] + 1e-6
        assert torso.BRICK_STRAP_Y < brick.ymin and brick.ymax < items["mini PC"].clash_solid.BoundingBox().ymin
        assert any(brick.xmin < x - 10.0 and x + 10.0 < brick.xmax for x in (-36.0, 36.0)), f"no strap crosses the {key}"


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

    power = [wire for wire in drawn.wires if wire[1] in wiring.POWER_COLORS]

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

    # only the hub's own 5 V power wire lands on the hub's box; the 12 V servo bus lands on Servo adapter (CARBON-4)
    servo_title, servo = box("48 V to 12 V servo converter")
    _, servo_adapter = box("Servo adapter")
    (supply,) = ends_on(hub)
    (servo_bus,) = ends_on(servo_adapter)
    assert servo_bus[2] == "12 V servo bus" and touches(servo, servo_bus[0][0])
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
