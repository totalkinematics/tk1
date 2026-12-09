"""The BOM pays for exactly what the design uses."""

from __future__ import annotations

from collections import Counter

import pytest
import yaml

from spec.robot import JOINTS, WHEEL_JOINTS
from tools import bom

pytestmark = pytest.mark.skipif(not bom.COMPONENTS_CSV.exists(), reason="run cad.export --files first")


def test_every_component_on_the_robot_has_a_bom_line() -> None:
    data = yaml.safe_load(bom.ITEMS.read_text())
    assert bom.uncovered(data, bom._components()) == []


def test_actuator_lines_buy_every_joint_plus_spares() -> None:
    lines = bom.build()
    bought = Counter()
    for line in lines:
        if line.category == "actuators":
            bought[line.name.split(" actuator")[0].split()[-1]] += line.qty
    needed = Counter(j.actuator.model for j in (*JOINTS, *WHEEL_JOINTS))
    data = yaml.safe_load(bom.ITEMS.read_text())
    spares = {item["key"]: item.get("spares", 0) for item in data["items"] if item["category"] == "actuators"}
    for model, count in needed.items():
        key = "05" if model == "EL05" else model
        assert bought[key] == count + spares[model], model


def test_actuator_lines_keep_their_item_notes() -> None:
    """A note on an actuator item (where and when its price was checked) reaches every order's line."""
    data = yaml.safe_load(bom.ITEMS.read_text())
    notes = {item["name"]: item.get("notes", "") for item in data["items"] if item["category"] == "actuators"}
    for line in bom.build():
        if line.category == "actuators":
            note = notes[line.name.rsplit(" (", 1)[0]]
            assert note in line.notes, line.name


def test_order_one_can_run_the_bench_gate() -> None:
    """C1 to C4 need the supply, the power board, the CAN hub, a Linux host for SocketCAN, and the bench screws."""
    data = yaml.safe_load(bom.ITEMS.read_text())
    order_one = {item["key"] for item in data["items"] if item.get("order") == 1}
    needed = {"bench-psu", "power-board", "can-hub", "mini-pc", "dump-fuse", "meters", "imu", "esp32"}
    assert needed <= order_one, f"order 1 is missing {sorted(needed - order_one)}"
    screws = [line for line in bom.build() if line.order == 1 and line.name.startswith("Screws, dowels")]
    assert screws and screws[0].qty > 0, "order 1 buys no screws for the bench fixtures and the stand"


def test_order_one_buys_one_of_each_arm_actuator_model() -> None:
    """C3's angle-after-power-cycle check runs on every arm model before the arm parts are cut (SN2-5), and C4 tests
    the legs' spare RS03 before order 4 (Fable BP-09)."""
    bought = Counter()
    for line in bom.build():
        if line.order == 1 and line.category == "actuators":
            bought[line.name.split(" actuator")[0].split()[-1]] += line.qty
    assert bought == {"RS02": 1, "RS00": 1, "05": 1, "RS03": 1}


def test_the_bench_supply_runs_behind_its_inlet_and_cover() -> None:
    """The LRS-600's AC side is an open screw block: order 1 buys a fused, switched inlet, and the cover is a part (BP2-06)."""
    import csv

    items = {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}
    kit = items["mains-kit"]
    assert kit["order"] == 1 and "C14" in kit["name"] and "fuse" in kit["name"] and "cord" in kit["name"]
    assert "X13" in items["bench-psu"]["notes"] and "mains-kit" in items["bench-psu"]["notes"]
    with bom.PARTS_CSV.open() as handle:
        assert "X13" in {row["id"] for row in csv.DictReader(handle)}
    assert bom.part_order("X13") == 1


def test_the_e_stop_has_both_nc_contacts_built_in() -> None:
    """One 2NC part, no add-on block nobody documents (BP2-04)."""
    items = {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}
    assert "estop-nc-block" not in items
    assert "2NC" in items["estop"]["name"]


def test_the_bench_actuators_have_their_mounting_screws() -> None:
    import csv

    with (bom.REPO / "cad" / "out" / "fasteners.csv").open() as handle:
        uses = [row["used_for"] for row in csv.DictReader(handle)]
    for use in (
        "RS03 body to X01",
        "RS02 body to X09",
        "X02 to the RS03 output",
        "X02 through X11 to the RS02 output",
        "RS06 body to X07",
        "RS00 body to X08",
        "X02 through X10 to the RS06 output",
        "X12 to the RS00 output",
        "X02 to X12",
    ):
        assert any(use in row for row in uses), f"no fastener listed for {use}"


def test_every_custom_part_is_priced_and_has_files() -> None:
    for line in bom.custom_lines(yaml.safe_load(bom.ITEMS.read_text())):
        assert line.qty > 0 and line.notes, line.name


def test_plan_and_build_quote_the_current_bom() -> None:
    """docs/plan.md and docs/build.md quote the BOM's totals as tools.bom computes them, rounded the same way."""
    data = yaml.safe_load(bom.ITEMS.read_text())
    lines = bom.build()
    per_order = {order: sum(line.total for line in lines if line.order == order) for order in bom.ORDER_NAMES}
    planned = bom.planned_cost(lines, data)
    everything = sum(per_order.values())
    expected = [f"${planned.sticker:,.0f}", f"${everything:,.0f}", f"${planned.landed:,.0f}"]
    expected += [f"${planned.landed + planned.tax:,.0f}", f"${planned.budget:,.0f}"]
    expected += [f"about ${round(cost, -1):,.0f}" for cost in per_order.values()]
    for doc in ("plan.md", "build.md"):
        text = (bom.REPO / "docs" / doc).read_text()
        missing = [figure for figure in expected if figure not in text]
        assert not missing, f"docs/{doc} does not quote {missing}; rerun tools.bom and update it"
    first = bom.cost(lines, data, 1)
    order_one = f"Order 1 alone lands at about ${first.landed:,.0f}, ${first.landed + first.tax:,.0f} with tax"
    assert order_one in (bom.REPO / "docs" / "build.md").read_text(), f"docs/build.md does not quote {order_one!r}"


def test_every_cut_part_goes_to_a_vendor_that_stocks_its_sheet() -> None:
    """A laser or sheet part is bought from a vendor that stocks its material at its thickness, never a near size."""
    import csv

    data = yaml.safe_load(bom.ITEMS.read_text())
    with bom.PARTS_CSV.open() as handle:
        parts = {row["id"]: row for row in csv.DictReader(handle)}
    vendors = {v["vendor"]: v for options in data["custom_parts"]["vendors"].values() for v in bom.as_list(options)}
    for line in bom.build():
        part_id = line.name.split()[0]
        part = parts.get(part_id)
        if line.category != "custom parts" or part is None or part["process"] not in ("laser", "sheet"):
            continue
        stock = vendors[line.vendor]["stock_in"].get(part["material"], [])
        inches = float(part["thickness_mm"]) / 25.4
        assert any(abs(inches - s) < 0.001 for s in stock), f"{part_id} {part['material']} {inches:.3f} in at {line.vendor}"


def test_every_order_2_cut_part_goes_to_one_laser_vendor() -> None:
    """R3-ST-12: T03 at 0.190 in was the only order-2 part that needed Xometry, a second quote and shipment."""
    import csv

    vendors = yaml.safe_load(bom.ITEMS.read_text())["custom_parts"]["vendors"]
    with bom.PARTS_CSV.open() as handle:
        parts = list(csv.DictReader(handle))
    off = [
        (part["id"], bom.cut_vendor(part, vendors)["vendor"])
        for part in parts
        if part["process"] in ("laser", "sheet") and bom.part_order(part["id"]) == 2
        and bom.cut_vendor(part, vendors)["vendor"] != "SendCutSend"
    ]
    assert not off, f"order-2 cut parts off SendCutSend: {off}"


def test_no_vendor_stocking_a_thickness_stops_the_build() -> None:
    part = {"id": "Z99", "process": "laser", "material": "6061-T6", "thickness_mm": "4.0"}
    data = yaml.safe_load(bom.ITEMS.read_text())
    with pytest.raises(SystemExit, match="Z99"):
        bom.cut_vendor(part, data["custom_parts"]["vendors"])


def test_order_two_buys_the_servos_their_own_converter() -> None:
    """PWR-06: the servo converter takes the bus (60 V or more in) and gives 12 V at 5 A or more, in the top half's order."""
    lines = [line for line in bom.build() if "RSDW60G-12" in line.name]
    assert [line.order for line in lines] == [2]
    assert "18 to 75 V in" in lines[0].name and "12 V 5 A" in lines[0].name


def test_the_pack_fuse_breaks_a_lipo_short_circuit() -> None:
    """PWR-07: two 6S packs can drive about 2.2 kA into a short; the MAXI breaks 1 kA, so the packs get a Class T fuse."""
    lines = [line for line in bom.build() if "JLLN050" in line.name]
    assert [line.order for line in lines] == [2]
    assert "20 kA DC" in lines[0].name
    text = (bom.REPO / "docs" / "build.md").read_text()
    assert "2.2 kA" in text and "JLLN050" in text


def test_order_one_buys_the_legs_spare_rs03_for_c4() -> None:
    """C4 measures an RS03 before the legs order is paid for: the spare comes in order 1, not with the legs."""
    lines = bom.build()
    bench = [line for line in lines if line.order == 1 and line.category == "actuators" and "RS03" in line.name]
    legs = [line for line in lines if line.order == 4 and "RS03" in line.name]
    assert [line.qty for line in bench] == [1]
    assert legs[0].qty == sum(1 for j in JOINTS if j.actuator.model == "RS03")
    assert "spare" not in legs[0].notes


def test_no_bom_line_covers_a_component_the_cad_does_not_have() -> None:
    """A `covers` name that no component carries pays for nothing: the line has drifted from the CAD (R3-PW-1)."""
    data = yaml.safe_load(bom.ITEMS.read_text())
    components = bom._components()
    stale = {item["key"]: name for item in data["items"] for name in item.get("covers", []) if name not in components}
    assert not stale, f"covers entries naming no component in cad/out/components.csv: {stale}"


def test_the_pack_fuse_and_its_rail_are_components_their_lines_pay_for() -> None:
    """R3-PW-1, R3-BP-7: the Class T block was bought but had no place or mass; the CAD carried the bench's MAXI."""
    items = {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}
    components = bom._components()
    (block,) = items["pack-fuse"]["covers"]
    assert "JLLN050" in block and "LFT300601C" in block and components[block] == 1
    rail, _holder = items["servo-feed"]["covers"]
    assert "DIN rail under the pack fuse block" in rail and components[rail] == 1
    assert "two CLIPFIX" in items["servo-feed"]["name"], "both end clamps hold the fuse block; the converter is board-mount"
    assert items["power-wiring"]["covers"] == [], "the MAXI holder is the bench fuse, not on the robot with its packs"
    assert not [name for name in components if "maxi" in name.lower()]


def test_every_torque_in_build_md_is_covered_by_a_bom_torque_tool() -> None:
    """OPUS-R8-2: every N·m setting in docs/build.md section 4's torque paragraphs must lie strictly above the bottom
    mark and at or below the top mark of a torque tool listed in bom/items.yaml, and the 13 mm socket for the 12 N·m
    M8 lift screws must be listed in the BOM."""
    import re

    items = {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}
    tools_name = items["tools"]["name"]
    assert "click torque wrench" in tools_name and "13 mm" in tools_name and "socket" in tools_name, tools_name
    ranges = [(float(lo), float(hi)) for lo, hi in re.findall(r"([\d.]+)\s+to\s+([\d.]+)\s+N·m", tools_name)]
    assert len(ranges) >= 3, f"expected 3 torque tool ranges in bom/items.yaml tools line, got {ranges}"

    build_md = (bom.REPO / "docs" / "build.md").read_text()
    sec4 = build_md.split("## 4. Hardware standards")[1].split("\n## ")[0]
    torque_start = sec4.index("- Torque:")
    torque_end = sec4.index("- Loctite 243")
    torque_text = " ".join(sec4[torque_start:torque_end].split())
    # Strip parenthetical tool-range labels and non-setting contextual values (friction torque, peak/limit/torque-out).
    cleaned = re.sub(r"\([^)]*\bto\b[^)]*N·m[^)]*\)", "", torque_text)
    cleaned = re.sub(r"[\d.]+\s+N·m of friction", "", cleaned)
    cleaned = re.sub(r"[\d.]+\s+N·m\s+(?:RS\d+\s+peak|peak|arm limit|clinch-nut torque-out)", "", cleaned)
    cleaned = re.sub(r"turns out of its plate at\s+[\d.]+\s+N·m", "", cleaned)
    cleaned = re.sub(r"never standard\s+[\d.–-]+\s+N·m\s+M5 torque", "", cleaned)
    torques = {float(m) for m in re.findall(r"([\d.]+)\s+N·m", cleaned)}
    expected = {0.35, 0.4, 0.6, 0.65, 0.75, 0.8, 1.0, 1.2, 1.3, 1.5, 1.8, 2.0, 2.2, 4.0, 12.0}
    assert expected <= torques, f"missing expected torques in docs/build.md section 4: {sorted(expected - torques)}"
    uncovered = [t for t in sorted(torques) if not any(lo < t <= hi for lo, hi in ranges)]
    assert not uncovered, f"OPUS-R8-2: docs/build.md torques {uncovered} not covered above bottom mark by {ranges}"
    # CARBON-R12-2: stale 0.5 N·m torque figure must never reappear in bom/items.yaml or bom/bom.csv.
    assert "0.5 N·m" not in items["tools"]["notes"], "CARBON-R12-2: stale 0.5 N·m in bom/items.yaml"
    bom_csv = (bom.REPO / "bom" / "bom.csv").read_text()
    assert "0.5 N·m" not in bom_csv, "CARBON-R12-2: stale 0.5 N·m in bom/bom.csv"
    assert "ISO 2768-m (±0.10 mm)" not in bom.ITEMS.read_text(), "CARBON-R12-1: flat ±0.10 mm ISO 2768-m claim in items.yaml"
    assert "ISO 2768-m (±0.10 mm)" not in bom_csv, "CARBON-R12-1: flat ±0.10 mm ISO 2768-m claim in bom.csv"


@pytest.mark.cad
def test_c4b_order2_fasteners_and_blind_thread_clearance_across_orders() -> None:
    """NEON-R15-3: Order-2 thermal gate C4b buys its own 8x ISO 10642 M4x10 (L03_L -> RS03) and 8x ISO 10642 M3x10
    (L08_L -> RS06) housing screws in order_2 without altering qty_legged, never forcing substitution of order 1's
    M4x12 (which bottoms -0.088 mm past RS03's 8.0 mm blind thread floor on thin 4.064 mm L03_L)."""
    import csv

    from cad import assembly, leg, waist
    from cad.lib import build as b
    from spec.actuators import RS03, RS06

    with bom.FASTENERS_CSV.open() as handle:
        rows = {row["fastener"]: row for row in csv.DictReader(handle)}

    m4x10 = rows["ISO 10642 M4x10 flat head, 10.9"]
    m3x10 = rows["ISO 10642 M3x10 flat head, 10.9"]
    assert int(m4x10["order_2"]) >= 8, f"NEON-R15-3: C4b M4x10 missing from order_2: {m4x10}"
    assert int(m3x10["order_2"]) >= 8, f"NEON-R15-3: C4b M3x10 missing from order_2: {m3x10}"
    assert int(m4x10["qty_legged"]) == 48, "C4b bench test screws must not inflate robot qty_legged mass"
    assert "C4b thermal test RS03 body to L03_L" in m4x10["used_for"]
    assert "C4b thermal test RS06 body to L08_L" in m3x10["used_for"]

    # Prove Order 1's M4x12 bottoms out on thin -0.1524 mm L03_L, while Order 2's M4x10/M3x10 clear by >= BOTTOM_CLEARANCE
    # even at simultaneous worst-case smallest ISO 10642 head, +js15 length, and -0.1524 mm ASTM B209 plate thickness.
    l03_tol = waist.plate_tol(leg.PLATE)
    m4x12_worst = b.flat_head_reach("M4", 12, leg.PLATE, cone=None, plate_tol=l03_tol)
    m4x10_worst = b.flat_head_reach("M4", 10, leg.PLATE, cone=None, plate_tol=l03_tol)
    assert m4x12_worst > RS03.geometry.body_bolts.depth, "M4x12 bottoms past RS03 8.0 mm floor on thin L03_L"
    assert RS03.geometry.body_bolts.depth - m4x10_worst >= b.BOTTOM_CLEARANCE, (
        RS03.geometry.body_bolts.depth,
        m4x10_worst,
    )

    m3x10_worst = b.flat_head_reach("M3", 10, leg.PLATE, cone=None, plate_tol=l03_tol)
    assert RS06.geometry.body_bolts.depth - m3x10_worst >= b.BOTTOM_CLEARANCE, (
        RS06.geometry.body_bolts.depth,
        m3x10_worst,
    )

    # Every bench/C1-C4b fixture fastener must be ordered in order 1 or 2 (never deferred to order 3 or 4).
    for f in assembly.fixtures().fasteners:
        assert f.order in (1, 2), f"bench/test fastener deferred past order 2: {f.use!r} -> order {f.order}"
        assert int(rows[f.spec][f"order_{f.order}"]) >= f.count, (f.spec, f.order, f.count)


def test_the_committed_bom_files_match_their_generator(tmp_path, monkeypatch) -> None:
    """tk1-power-bom-docs-16: committed bom/bom.csv and docs/bom.md match tools.bom.write() byte-for-byte."""
    committed_csv = bom.BOM_CSV.read_text()
    committed_md = bom.BOM_MD.read_text()
    monkeypatch.setattr(bom, "BOM_CSV", tmp_path / "bom.csv")
    monkeypatch.setattr(bom, "BOM_MD", tmp_path / "bom.md")
    bom.write(bom.build(), yaml.safe_load(bom.ITEMS.read_text()))
    assert (tmp_path / "bom.csv").read_text() == committed_csv, "run tools.bom and commit bom/bom.csv"
    assert (tmp_path / "bom.md").read_text() == committed_md, "run tools.bom and commit docs/bom.md"


def test_build_doc_quotes_the_current_estimate_totals() -> None:
    """tk1-power-bom-docs-14: docs/build.md quotes the computed estimated-price totals, not a stale rounded guess."""
    lines = bom.build()
    planned_est = sum(line.total for line in lines if line.order in bom.PLANNED_ORDERS and line.basis != "listed")
    all_est = sum(line.total for line in lines if line.basis != "listed")
    text = (bom.REPO / "docs" / "build.md").read_text()
    assert f"${planned_est:,.0f}" in text, f"docs/build.md missing planned estimate total ${planned_est:,.0f}"
    assert f"${all_est:,.0f}" in text, f"docs/build.md missing all-orders estimate total ${all_est:,.0f}"


def test_amazon_robstride_order_2_and_4_carts_wait_for_jlccnc_shipment() -> None:
    """R4 NEON-6: docs/bom.md Order 2 and Order 4 cart tables must match docs/build.md's JLCCNC ship gate
    for Amazon (RobstrideDynamics) so builders do not burn Amazon's 30-day return window early."""
    data = yaml.safe_load(bom.ITEMS.read_text())
    vendor = "Amazon (RobstrideDynamics)"
    assert "RCDrone" in bom.seller(vendor, data, 1).when
    assert "JLCCNC" in bom.seller(vendor, data, 2).when
    assert bom.seller(vendor, data, 3).when == "With the order"
    assert "JLCCNC" in bom.seller(vendor, data, 4).when

    bom_md = bom.BOM_MD.read_text()
    for order in (2, 4):
        carts_sec = bom_md.split(f"### Order {order} carts")[1].split("\n## ")[0]
        row = next(line for line in carts_sec.splitlines() if f"| {vendor} |" in line)
        place_it = row.split("|")[2].strip()
        assert "JLCCNC" in place_it and place_it != "With the order", f"Order {order} cart row: {row}"


def test_fastener_sizes_excludes_vendor_supplied_and_sendcutsend_installed_hardware() -> None:
    """R5 NEON-R4-5: tools/bom.py:fastener_sizes() must not double-count Misumi-supplied (HBLFSSW8-SET)
    or SendCutSend-installed (PEM S-M3-1 / PEM S-M4-0) hardware as McMaster-Carr packs, while keeping
    Order 4's conditional Xometry clinch-nut fallback budgeted."""
    import csv

    with bom.FASTENERS_CSV.open() as handle:
        rows = list(csv.DictReader(handle))

    sizes = bom.fastener_sizes()
    for order in bom.ORDER_NAMES:
        col = f"order_{order}"
        all_rows = [row for row in rows if int(row[col]) > 0]
        excluded = [
            row
            for row in all_rows
            if ("supplied in" in row["fastener"].lower() or "installed by sendcutsend" in row["fastener"].lower())
        ]
        expected_mcmaster = len(all_rows) - len(excluded)
        assert sizes[order] == expected_mcmaster, (
            f"order {order}: fastener_sizes()={sizes[order]} != McMaster-only count {expected_mcmaster} "
            f"(excluded {[r['fastener'] for r in excluded]})"
        )
    # Confirm we actually excluded non-McMaster hardware in Orders 1, 2, 3 and kept Order 4's Xometry fallback
    assert any("HBLFSSW8-SET" in row["fastener"] and int(row["order_1"]) > 0 for row in rows)
    assert any("installed by SendCutSend" in row["fastener"] and int(row["order_2"]) > 0 for row in rows)
    assert any("installed by SendCutSend" in row["fastener"] and int(row["order_3"]) > 0 for row in rows)
    xometry_o4 = [row for row in rows if "installed by Xometry" in row["fastener"] and int(row["order_4"]) > 0]
    assert len(xometry_o4) == 1 and not bom.is_vendor_supplied_fastener(xometry_o4[0]["fastener"])

    # docs/build.md Orders 1 & 2 and Section 4 must note skipping Misumi/SendCutSend rows
    build = (bom.REPO / "docs" / "build.md").read_text()
    placing1 = build.split("### Placing order 1")[1].split("Arrival checks")[0]
    placing2 = build.split("### Placing order 2")[1].split("Order-2 arrival checks")[0]
    sec4 = build.split("## 4. Hardware standards")[1].split("\n## ")[0]
    assert "Misumi" in next(line for line in placing1.splitlines() if "McMaster-Carr" in line)
    assert "SendCutSend" in next(line for line in placing1.splitlines() if "McMaster-Carr" in line)
    assert "SendCutSend" in next(line for line in placing2.splitlines() if "McMaster-Carr" in line)
    assert "Misumi" in sec4 and "SendCutSend" in sec4


def test_order_1_buys_a_ferrule_crimper_whenever_harness_uses_ferrules() -> None:
    """R7 NEON-2: six power/stop leads in tools/harness.py mandate ferruled wire ends (including C1
    PRE/DIS_R and EM_NO screw terminals); Order 1 tools must include a bootlace ferrule crimper."""
    from tools import harness

    ferruled = [
        row
        for table in (harness.POWER_LEADS, harness.BENCH_LEADS)
        for row in table
        if "ferrule" in row[3].lower()
    ]
    assert len(ferruled) >= 5, f"expected >= 5 ferruled leads in harness tables, found {len(ferruled)}"

    items = {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}
    tools_line = items["tools"]
    assert tools_line["order"] == 1
    assert "ferrule crimper" in tools_line["name"].lower(), tools_line["name"]
    assert "22 to 10 AWG" in tools_line["name"] or "23 to 10 AWG" in tools_line["name"], tools_line["name"]


def test_order_1_buys_c1_branch_load_and_dc_switch_matching_direct_proof() -> None:
    """R7 OPUS-2: Order 1 must budget the C1 direct 0x8001 branch-load resistor assembly and DC-rated
    switch matching C1's resistance/current/pulse-power spec, with its switched XT30 lead in BENCH_LEADS."""
    import re

    from tools import harness

    items = {item["key"]: item for item in yaml.safe_load(bom.ITEMS.read_text())["items"]}
    assert "branch-load" in items, "bom/items.yaml is missing Order 1 'branch-load' line for C1 0x8001 direct proof"
    load = items["branch-load"]
    assert load["order"] == 1 and load["category"] == "test" and load["covers"] == []
    name_and_notes = f"{load['name']} {load.get('notes', '')}"
    assert "HS100" in load["name"] and "8.2 ohm" in load["name"] and "parallel" in load["name"]
    assert "4.1 ohm" in load["name"]
    m_sw = re.search(r"(?:>=|at least)\s*(\d+)\s*V\s*DC.*?(?:>=|at least)\s*(\d+)\s*A", load["name"])
    assert m_sw and int(m_sw.group(1)) >= 60 and int(m_sw.group(2)) >= 15, load["name"]

    # Verify resistance, +/-5% current window (strictly inside 10..12.5 A), and combined 5 s pulse rating
    r_eff = 8.2 / 2.0
    i_nom = 48.0 / r_eff
    p_nom = 48.0 * i_nom
    assert 10.0 < 48.0 / (r_eff * 1.05) < i_nom < 48.0 / (r_eff * 0.95) < 12.5
    pulse_rating_5s = 2 * 500.0  # Arcol/Ohmite HS100 datasheet: 5x 100 W for 5 s per resistor
    assert pulse_rating_5s >= p_nom and pulse_rating_5s >= 600.0
    assert "500 W" in name_and_notes and "1,000 W" in name_and_notes

    # Verify docs/build.md C1 direct proof matches the BOM's 4.1 ohm / 11.7 A / 562 W figure
    build = (bom.REPO / "docs" / "build.md").read_text()
    c1 = next(line for line in build.splitlines() if line.startswith("| C1 |"))
    direct = c1[c1.index("Direct proof of 0x8001 act-timing") :]
    assert "4.1 ohm" in direct and "11.7 A" in direct and "562 W" in direct

    # Verify tools/harness.py BENCH_LEADS includes the switched XT30 female branch-load lead matching XT30PW-M (R8 NEON-4)
    load_leads = [row for row in harness.BENCH_LEADS if "0x8001" in row[0] or "branch-load" in row[0].lower()]
    assert len(load_leads) == 1, load_leads
    assert load_leads[0][1] == "14 AWG" and "XT30 female" in load_leads[0][3] and "XT30U-F" in load_leads[0][3]
    assert "XT30PW-M" in load_leads[0][3] and "switch" in load_leads[0][3].lower()
    assert "XT30 male at the board" not in load_leads[0][3]
    assert "plain XT30 male" not in name_and_notes and "XT30 female" in name_and_notes and "XT30U-F" in name_and_notes
    harness_md = (bom.REPO / "docs" / "harness.md").read_text()
    assert "XT30 male at the board" not in harness_md and "XT30 female (XT30U-F" in harness_md

    # Verify genuine DC hydraulic-magnetic curve (not 50/60 Hz AC 63F) and realistic DigiKey pricing (R9 NEON-5)
    assert "63F" not in name_and_notes and "723-1481-ND" not in name_and_notes, (
        "Airpax 63F is a 50/60 Hz AC motor-start curve; branch-load must specify a DC (5x) or DC/60Hz (7x) breaker"
    )
    assert "IEL1-1-51-20.0-01-V" in name_and_notes and "80 V DC" in name_and_notes
    assert "51" in name_and_notes and "52" in name_and_notes and "72" in name_and_notes
    assert float(load["unit"]) >= 80.0, f"branch-load unit price {load['unit']} underprices two HS100 8R2 J + IEL1-1-51-20.0-01-V"
    assert "~22 USD" not in name_and_notes

    # R10 CARBON-R9-2: #10 (M5) insulated ring/fork terminals for 14 AWG on IEL1-1-51-20.0-01-V's #10-32 screws
    assert "#10" in load["name"] and "M5" in load["name"]
    assert "ring or fork" in load["name"].lower() and "14 awg" in load["name"].lower()
    assert "#10-32" in load["name"]
    assert "#10" in load_leads[0][3] and "M5" in load_leads[0][3] and "#10-32" in load_leads[0][3]
    assert "insulated ring or fork" in load_leads[0][3].lower()
    assert "#10 (M5)" in harness_md and "#10-32" in harness_md
    # R11 deep-w3 m8: accurate breaker capacity wording (38% spare capacity / 62% above 12.3 A, not ">38% margin above")
    assert ">38% margin above the 12.3 A" not in name_and_notes
    assert "62% above" in name_and_notes


def test_bom_cost_passes_order_and_cost_add_validates_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    """R11 deep-w3 m6: cost() must pass order to seller() just like cart_table(), and Cost.__add__ must
    reject summing costs with mismatched tax_rate or contingency."""
    seen_orders: list[int | None] = []
    real_seller = bom.seller

    def spy_seller(vendor: str, data: dict, order: int | None = None) -> bom.Seller:
        seen_orders.append(order)
        return real_seller(vendor, data, order)

    monkeypatch.setattr(bom, "seller", spy_seller)
    data = yaml.safe_load(bom.ITEMS.read_text())
    lines = bom.build()
    bom.cost(lines, data, 2)
    assert seen_orders and all(o == 2 for o in seen_orders), seen_orders

    c1 = bom.Cost(100.0, 0.0, 10.0, 0.07, 0.15)
    c2 = bom.Cost(50.0, 0.0, 5.0, 0.08, 0.15)
    c3 = bom.Cost(50.0, 0.0, 5.0, 0.07, 0.20)
    with pytest.raises(ValueError, match="tax_rate"):
        _ = c1 + c2
    with pytest.raises(ValueError, match="contingency"):
        _ = c1 + c3




