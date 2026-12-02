"""Fable R4, fix batch 3: the order-2 hardware still open after batches 1 and 2, and the build-guide text tied to it.

Each test names the finding it holds. The guide is held to the constants it quotes: safety limits from
lowlevel/safety.py, torques and the assembly order from the CAD, counts and totals from the BOM. The guide's
procedures and gates are in tests/test_review_r4_guide.py.
"""

from __future__ import annotations

import csv
import math
import re

import pytest
import yaml

from lowlevel.safety import LIMITS
from spec.robot import TARGET_MASS_KG
from tools import bom

BUILD = bom.REPO / "docs" / "build.md"
PLAN = bom.REPO / "docs" / "plan.md"
needs_cad_out = pytest.mark.skipif(not bom.COMPONENTS_CSV.exists(), reason="run cad.export --files first")


def _flat(text: str) -> str:
    return " ".join(text.split())


def _rows() -> dict[str, str]:
    return {line.split("|")[1].strip(): line for line in BUILD.read_text().splitlines() if line.startswith("| C")}


def _section(title: str, level: str = "## ") -> str:
    text = BUILD.read_text()
    start = text.index(title)
    ends = [i for i in (text.find("\n## ", start + 1), text.find("\n### ", start + 1)) if i > 0]
    end = min(ends) if level == "### " else text.index("\n## ", start + 1)
    return text[start:end]


def _items() -> dict[str, dict]:
    return {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}


def _steps(section: str) -> dict[int, str]:
    """A numbered list's steps, each with its continuation lines."""
    steps: dict[int, str] = {}
    number = None
    for line in section.splitlines():
        match = re.match(r"(\d+)\. ", line)
        if match:
            number = int(match.group(1))
            steps[number] = line
        elif number is not None and line.startswith("   "):
            steps[number] += " " + line.strip()
        elif line.strip():
            number = None
    return steps


# --- R4-PW-2: a hot resistor damps first and cuts later, with the supervisor's own numbers


def test_the_guide_gives_the_resistor_cut_the_supervisors_delay() -> None:
    """At 200e578 section 7 said the daemon 'damps, and switches motor power off' and C6a 'within 2 s': an immediate
    cut, which batch 2 replaced with ten packets, damping, and a cut resistor_cut_after seconds later."""
    wiring = _flat(_section("## 7. Wiring"))
    cut = f"{LIMITS.resistor_cut_after:g} s"
    assert f"once {LIMITS.resistor_hot_packets} packets in a row" in wiring
    assert f"switches motor power off at the power board {cut} later if the cutoff still reads open" in wiring
    assert f"again every {LIMITS.resistor_cut_retry:g} s" in wiring
    assert f"only after {LIMITS.bridge_debounce_samples} samples in a row" in wiring
    assert "damps, and switches motor power off at the power board, repeating" not in wiring
    row = _rows()["C6a"]
    assert "motor power goes off within 2 s" not in row
    assert f"Motor power goes off {cut} after that, if the cutoff is still open, not at once" in row
    assert f"wants {LIMITS.resistor_hot_packets} packets in a row" in row
    assert "`power-status` still shows motor power on" in row


def test_c3b_and_c6_fit_the_pull_ups_and_solder_the_bridge_leads() -> None:
    rows = _rows()
    c3b = rows["C3b"]
    assert "each pin with a 3.3 kohm pull-up to 3V3 and 100 nF to GND soldered on the SuperMini" in c3b
    assert "a second ST-22 cutoff" in c3b and "GPIO 6" in c3b, "R4-PW-9: the bench wires and checks cutoff 1"
    assert "the cutoff open, `sysid.bench power-clear --channel can4`" in c3b and "is refused with nothing sent" in c3b
    c6 = rows["C6"]
    assert "Solder the stop leads at the bridge in place of the bench's jumpers" in c6
    for lead in ("NC 1 pair to GPIO 4 and GND", "cutoff 1's pair to GPIO 6 and GND", "to GPIO 5"):
        assert lead in c6, lead
    assert "3.3 kohm pull-ups and the 100 nF capacitors from C3b stay on GPIO 4 and GPIO 6" in c6


# --- R4-PW-9: one staging for cutoff 1, and a BOM note that matches the wiring


def test_cutoff_1_is_staged_once_and_the_bom_note_matches_the_wiring() -> None:
    wiring = _flat(_section("## 7. Wiring"))
    assert "the first NC and cutoff 1 wait for the bridge" not in wiring
    assert "go to the bridge on jumpers at C3b, and both are soldered into the harness at C6" in wiring
    note = _items()["thermal-cutoff"]["notes"]
    assert "in the e-stop's NC sense loop to the IMU bridge" not in note
    assert "GPIO 6" in note and "C3b" in note and "C6" in note


# --- R4-SN-1, R4-ST-8: C3b measures the board the carrier is drawn for


@pytest.mark.cad
def test_c3b_measures_the_breakout_against_the_carriers_numbers() -> None:
    from cad import torso

    length, width, _ = torso.IMU_BOARD
    xs = sorted({x for x, _ in torso.ADAFRUIT_4754["holes"]})
    ys = sorted({y for _, y in torso.ADAFRUIT_4754["holes"]})
    row = _rows()["C3b"]
    assert f"{length:.1f} x {width:.1f} mm" in row
    assert f"holes {xs[1] - xs[0]:.1f} x {ys[1] - ys[0]:.1f} mm apart" in row
    assert "Print T07" in row and "`ADAFRUIT_4754`" in row and "before order 2" in row
    assert "I2C or SPI" not in row, "R4-SN: the design is I2C; nothing exists for SPI"


# --- R4-SN-3: the neck zero allows for the camera's pitch


# --- R4-ST-2, R4-BP-9: the torso goes together in the order the CAD allows, at stated torques


@pytest.mark.cad
def test_the_torso_steps_fit_the_lift_screws_before_what_blocks_them() -> None:
    from cad import torso

    steps = _steps(_section("### Torso (P04, T01 to T06) on the stand", "### "))
    lift = next(n for n, text in steps.items() if "lift points" in text)
    assert f"{torso.LIFT_TORQUE:g} N·m" in steps[lift] and "13 mm socket" in steps[lift]
    assert "paint line" in steps[lift] and "ring lies across the robot" in steps[lift]
    for name in torso.FITTED_AFTER_LIFT_SCREWS:
        label = "RS02 shoulder pitch housing" if name.startswith("RS02") else name
        first = min(n for n, text in steps.items() if label in text)
        assert first > lift, f"step {first} fits {name} before the lift screws of step {lift}"
    shoulder = next(text for text in steps.values() if "RS02 shoulder pitch housing" in text)
    assert f"{torso.SHOULDER_CLOCK:g} degrees" in shoulder and f"{torso.SHOULDER_CLOCK - 180:.0f} degrees to the rear" in shoulder
    assert "T07" in steps[1] and "M3 standoffs" not in BUILD.read_text(), "R4-BP-10: the bridge sits on carrier T07"
    assert "X arrow" in steps[1], "R4-SN-2: the face-down board's orientation is named"


@pytest.mark.cad
def test_section_4_carries_the_cads_torques() -> None:
    from cad import stand, torso, waist
    from cad.lib import build as b

    section = _flat(_section("## 4. Hardware standards"))
    assert f"M4 into the lower module's clinch nuts, {waist.TAB_TORQUE:g} N·m" in section
    assert f"with {waist.TAB_THREADLOCKER} and never 243" in section
    assert f"turns out of its plate at {waist.NUT_TORQUE_OUT:g} N·m" in section
    assert f"The two M8 lift screws {torso.LIFT_TORQUE:g} N·m" in section
    assert f"Every M8 of the stand {stand.M8_TORQUE:g} N·m" in section
    assert f"M3 {b.NYLOC_TORQUE['M3']:g} N·m and M4 {b.NYLOC_TORQUE['M4']:g} N·m" in section
    assert "Loctite 243 on every screw into metal, then" not in section
    tab = f"{waist.TAB_TORQUE:g} N·m"
    torso_steps = _flat(_section("### Torso (P04, T01 to T06) on the stand", "### "))
    swap = _flat(_section("### Changing the lower module", "### "))
    for text in (torso_steps, swap):
        assert tab in text and waist.TAB_THREADLOCKER in text and "never 243" in text
    assert f"takes {stand.M8_TORQUE:g} N·m" in _flat(_section("### The stand (S01, S02)", "### "))
    assert waist.TAB_THREADLOCKER in _items()["consumables"]["name"]
    # The lift torque stays well inside the screw and the sheet it clamps.
    preload = torso.LIFT_TORQUE / (0.2 * 0.008)
    assert preload < 0.5 * 36.6 * 580.0, "under half an 8.8 M8's proof load"
    washer = math.pi / 4 * (b.WASHER_OD["M8"] ** 2 - b.SCREWS["M8"].clearance ** 2)
    assert preload / washer < 0.5 * 193.0, "under half of 5052-H32's yield under the washer"


@pytest.mark.cad
def test_the_arm_steps_press_the_dowels_the_cad_buys() -> None:
    from cad import arm

    dowels = [f for f in arm.build().fasteners if "dowel" in f.spec and ("shoulder roll" in f.use or "elbow" in f.use)]
    assert {f.count for f in dowels} == {2}, [(f.use, f.count) for f in dowels]
    steps = _flat(_section("### Arm (A01 to A11) and gripper, twice", "### "))
    assert "Set its 2 dowels, with retaining compound, into the RS00 output" in steps
    assert "Set 2 dowels, with retaining compound, into the shoulder roll RS02 output" in steps
    assert "3 dowels" not in steps
    assert "two dowels each, not three" in _flat(_section("## 4. Hardware standards"))


# --- R4-BP-10, R4-BP-11: section 3 names what the CAD's parts list asks for


@needs_cad_out
def test_section_3_names_every_printed_part_and_every_clinch_nut_part() -> None:
    from cad.lib import build as b

    section = _section("## 3. Getting the custom parts made")
    with bom.PARTS_CSV.open() as handle:
        parts = list(csv.DictReader(handle))
    print_row = next(line for line in section.splitlines() if line.startswith("| Print |"))
    sentences = re.split(r"\. |\|", section)
    for part in parts:
        if part["process"] == "print":
            assert f"`{part['id']}`" in print_row or f"{part['id']}.step" in print_row, f"{part['id']} is not in the print row"
        if "clinch" in part["notes"]:
            asked = [s for s in sentences if "PEM S-M" in s and re.search(rf"\b{part['id']}\b", s)]
            assert asked, f"{part['id']} takes clinch nuts and no sentence of section 3 asks for them by part"
    assert "T03 (0.190 in)" not in section, "T03 is 0.187 in at SendCutSend since cbd0e00"
    cone = b.VENDOR_CONES["M3"]
    t01 = next(p for p in parts if p["id"] == "T01")
    share = round(100 * cone.depth / float(t01["thickness_mm"]))
    assert f"M3 cone {cone.major:.1f} mm across and {cone.depth:g} mm deep, {share}% of the thickness" in section


# --- R4-BP-8, R4-BP-11: no feet, the bar's real size, the BOM's own counts


@needs_cad_out
def test_stale_statements_are_gone_and_the_counts_are_the_boms() -> None:
    from cad import bench, stand

    text = BUILD.read_text()
    assert "brackets and feet" not in text and "the stand feet" not in text
    assert "25 x 6 mm flat bar" not in text and "the 25 x 6 bar" not in text
    width, thick = bench.BAR
    assert f"1 x 1/4 in ({width:g} x {thick:g} mm) flat bar" in text
    modulus = width * thick**2 / 6.0
    assert f"bend at {20e3 / modulus:.0f} MPa at 20 N·m" in _flat(text)
    assert "The reamers and the countersink bit are needed when the plates land" not in text
    lines = bom.build()
    actuators = [line for line in lines if line.category == "actuators"]
    legs = sum(line.qty for line in actuators if line.order == 4)
    order_4 = next(line for line in text.splitlines() if line.startswith("| 4 |"))
    assert f"The legs: {legs} actuators" in order_4
    planned = [line for line in actuators if line.order != 3]
    plan = PLAN.read_text()
    assert f"${sum(a.total for a in planned):,.0f} for the planned {sum(a.qty for a in planned)}" in plan
    assert f"${sum(a.total for a in actuators):,.0f} for all {sum(a.qty for a in actuators)}" in plan
    stand_cost = sum(line.total for line in lines if line.category == "stand" or line.name.split()[0] in ("S01", "S02"))
    stand_row = next(line for line in plan.splitlines() if line.startswith("| Stand |"))
    assert f"about ${stand_cost:,.0f}" in stand_row and f"{stand.BOARD_HALF / 10:.1f} cm away" in stand_row
    assert "It now hangs under the battery tray" not in plan and "T07" in plan
    assert "which five laser parts are drawn in" not in plan and "ordered during phase 1" not in plan
    notes = _items()["mains-kit"]["notes"]
    assert "the T 10 A fuse ends that" not in notes and "The inlet is the limit, not the fuse" in notes


@pytest.mark.cad
def test_the_plan_states_the_cads_mass_and_the_hoist_is_sized_for_the_budget() -> None:
    from cad import assembly
    from tools import fixtures

    robot = assembly.robot()
    parts = sum(item.mass for item in assembly.place(robot))
    fasteners = sum(f.mass for f in assembly.fastener_masses(robot))
    top = assembly.top()
    top_kg = sum(i.mass for i in assembly.place(top)) + sum(f.mass for f in assembly.fastener_masses(top))
    row = next(line for line in PLAN.read_text().splitlines() if line.startswith("| Mass |"))
    assert f"{parts + fasteners:.1f} kg on legs in the CAD" in row
    assert f"{parts:.2f} kg of parts and {fasteners:.2f} kg of fasteners" in row
    assert f"The top module alone is {top_kg:.1f} kg" in row
    assert fixtures.ROBOT_KG == TARGET_MASS_KG >= parts + fasteners
    assert 7.0 <= fixtures.DESIGN_LOAD / (fixtures.ROBOT_KG * 9.81) <= 8.0, "'seven to eight times its weight'"
    assert fixtures.SAND_KG > fixtures.ROBOT_KG, "'it weighs more than the robot'"
    generated = (bom.REPO / "docs" / "fixtures.md").read_text()
    assert f"weighs up to {TARGET_MASS_KG:.2f} kg on its legs" in generated and "weighs 19.8 kg" not in generated


# --- R4-BP-3: order 2 and order 4 have a placement sequence and arrival checks


# --- R4-PW-3: C2 settles the voltage byte order against a meter


# --- R4-PW-6: the branch overcurrent trip is stated, with what to do until the driver writes it


# --- R4-PW missing: the structure's grounding is decided, and a session has an end


# --- the RobStride email goes with order 1 and asks the board's questions too


# --- section 9: the lap rule is the overload allowance batch 2 put in `walk` and `status`


# --- smaller rows picked up: R4-BP-7, R4-ST-9, R4-BP-12, the 5 V reading, spares


@pytest.mark.cad
def test_the_base_board_may_be_cut_back_to_the_table_edge() -> None:
    """R4-ST-9: the board reaches 10 cm under the table; cut back to 205 mm it must still stand the 30 N push."""
    from cad import stand, torso
    from cad.check import REACH_POSE, default_pose
    from tests import test_stand_tip as tip

    step = _flat(_section("### The stand (S01, S02)", "### "))
    cut = float(re.search(r"cut the board's front edge back to (\d+) mm from its centre", step).group(1))
    mass, centre = tip._mass_and_centre({**default_pose(), **REACH_POSE})
    height = torso.SHOULDER_Z - stand.FLOOR_Z
    strip = (stand.BOARD_HALF - cut) * 2 * stand.BOARD_HALF * stand.BOARD * stand.PLY_DENSITY
    x = (mass * centre[0] - strip * (cut + stand.BOARD_HALF) / 2) / (mass - strip)
    push = (mass - strip) * tip.G * (cut - x) / height
    uncut = mass * tip.G * (stand.BOARD_HALF - centre[0]) / height
    assert push >= tip.PUSH_N
    assert f"a {int(push)} N push at the shoulder, against {int(uncut)} N uncut" in step, "whole newtons, rounded down"
    assert f"reaches {(stand.BOARD_HALF - 150 - 52) / 10:.0f} cm under the table" in step


def test_order_2_buys_what_its_steps_call_for() -> None:
    items = _items()
    wiring = items["torso-wiring"]
    assert wiring["order"] == 2
    for thing in ("18 AWG", "20 AWG", "5.5 x 2.5 mm DC barrel plug", "hook-and-loop strap", "0.5 mm adhesive felt", "grommet for a 7 mm hole", "ring or solder tags", "DuPont leads for the BNO085"):
        assert thing in wiring["name"], thing
    props = items["props"]
    assert props["order"] == 2
    for thing in ("4 cm red block", "green pad", "0.5 kg bottle", "table 0.5 to 0.6 m high"):
        assert thing in props["name"], thing
    harness = (bom.REPO / "docs" / "harness.md").read_text()
    for gauge in set(re.findall(r"\| (\d\d AWG)", harness)):
        bought = " ".join(items[key]["name"] for key in ("wiring", "torso-wiring", "tether"))
        assert gauge in bought or gauge.replace(" AWG", "") + " and" in bought, f"harness.md cuts {gauge}; no line buys it"


def test_c7_reads_the_5_v_rail_and_the_plan_names_the_single_parts() -> None:
    assert "power board's 5 V lead reads under 0.5 A" in _rows()["C7"]
    risks = PLAN.read_text().split("## Risks")[1]
    assert "The power board and the CAN hub are single parts from one seller" in risks
    assert "Check its stock at the reseller before the bench gate is called passed" in risks
    assert "drill press" in _section("## 1. Regenerate the build files") and "PA6-CF" in _section("## 1. Regenerate the build files")
