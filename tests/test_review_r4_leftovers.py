"""Fable R4, the small rows left after the fix batches: lines the guide lacked and one label the CAD had wrong.

Numbers the guide quotes are read from where they live (sysid/bench.py, lowlevel/safety.py, the BOM's vendor table).
The camera's limits are typed here a second time, from the RealSense D400 series datasheet, document 337029-017,
revision 023, March 2026.
"""

from __future__ import annotations

import csv
import math
import re

import pytest
import yaml

from cad import waist
from lowlevel.daemon import Daemon
from lowlevel.safety import LIMITS
from sim.world import SimRobot
from spec.robot import STAND
from sysid import bench
from tests.test_review_r4_order2 import _items, _rows, _section, needs_cad_out
from tools import bom

IMU_LINK = ("imu_hz", "imu_gaps", "imu_crc_drops", "imu_reopens", "imu_arrival_gap_max_ms")


def test_c6_c7_and_c9_read_the_imu_link_fields_that_status_reports() -> None:
    """R4-SN-10: `status` has reported the bridge's link health since round 3 and no step read it. C3b's log is taken
    alone on a PC port; on the robot the bridge shares a hub with the cameras."""
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.step(5)
        status = daemon.call("status", {})
    finally:
        daemon.stop()
    low, high = bench.IMU_RATE
    rows = _rows()
    for step in ("C6", "C7", "C9"):
        passes = rows[step].split("|")[4]
        for key in IMU_LINK:
            assert key in status, f"the daemon's status has no {key}"
            assert f"`{key}`" in passes, f"{step}'s pass column does not read {key}"
        assert f"`imu_hz` stays {low:.0f} to {high:.0f}" in passes or f"`imu_hz` {low:.0f} to {high:.0f}" in passes, step
        assert f"`imu_arrival_gap_max_ms` ends under {bench.IMU_GAP_LIMIT * 1000:.0f}" in passes or (
            f"`imu_arrival_gap_max_ms` under {bench.IMU_GAP_LIMIT * 1000:.0f}" in passes
        ), step
    asked = re.search(r"lowlevel\.client status --keys ([a-z_,]+)", rows["C6"]).group(1).split(",")
    assert asked == list(IMU_LINK), "C6's command asks for the five fields, and the client refuses a key status lacks"
    assert "before the unplug test" in rows["C6"], "the unplug test adds a reopen"
    assert "with every camera open" in rows["C7"]
    assert f"newest sample is {LIMITS.imu_timeout * 1000:.0f} ms old" in rows["C9"]


def test_c7_reads_the_cameras_own_temperature_against_its_datasheet() -> None:
    """R4-SN, missing: a camera whose datasheet asks for an aluminium bracket sits on a PA12 rib in a closed shell,
    and nothing measured it. librealsense answers its temperature options only while the asking process streams
    (src/ds/ds-options.cpp: "query is available during streaming only"), so the step frees the camera first."""
    _, _, what, command, passes, _ = _rows()["C7"].split("|")
    assert "stop the MCP server and within 10 s run" in what + command
    for name in ("rs.option.asic_temperature", "rs.option.projector_temperature", "p.start()"):
        assert name in what + command, name
    assert "tape the thermocouple's bead to the RealSense's case" in what + command
    case, laser, processor, margin = 50, 60, 85, 5  # Table 3-55; Table 3-26; Table 7-11; section 3.8.2.2
    assert "337029-017 revision 023" in passes
    assert f"reads under {case} C" in passes and "(Table 3-55)" in passes
    assert f"is under {laser - margin}, which is {margin} under the {laser}" in passes and "(Table 3-26)" in passes
    assert f"is under {processor - margin}, {margin} under the {processor}" in passes and "(Table 7-11)" in passes
    assert "One over is a stop and a question" in passes


ARDUINO_PINS = {
    "esp32:esp32": "3.3.12",
    "Adafruit BNO08x": "1.2.7",
    "Adafruit BusIO": "1.17.4",
    "Adafruit Unified Sensor": "1.1.15",
}
"""What imu_bridge.ino was compiled against on 2026-11-21 (arduino-cli 1.5.1, 335,406 bytes). A version changes here
and in docs/software.md together, after a compile."""


def test_software_md_pins_the_compile_of_the_imu_bridge_sketch() -> None:
    """R4-SN, missing since round 3: the guide named neither the ESP32 core's version nor the library's, and the
    sketch calls sh2 functions inside Adafruit's library that an update may move."""
    sketch = bom.REPO / "lowlevel" / "firmware" / "imu_bridge"
    assert "#include <Adafruit_BNO08x.h>" in (sketch / "imu_bridge.ino").read_text()
    section = (bom.REPO / "docs" / "software.md").read_text().split("### IMU bridge firmware")[1].split("\n### ")[0]
    commands = [line for line in section.splitlines() if line.startswith("arduino-cli ")]
    core, libraries, compile_, upload = commands
    assert core.startswith(f"arduino-cli core install esp32:esp32@{ARDUINO_PINS['esp32:esp32']} --additional-urls https://")
    pinned = dict(re.findall(r'"([^"@]+)@(\d+\.\d+\.\d+)"', libraries))
    assert libraries.startswith("arduino-cli lib install --no-deps ") and pinned == {
        name: version for name, version in ARDUINO_PINS.items() if name != "esp32:esp32"
    }, "every library at one version, and no dependency pulled in at its newest"
    fqbn = "--fqbn esp32:esp32:esp32c3:CDCOnBoot=cdc"
    assert compile_ == f"arduino-cli compile {fqbn} lowlevel/firmware/imu_bridge"
    assert upload == f"arduino-cli upload {fqbn} --port /dev/tk1-imu lowlevel/firmware/imu_bridge"


@needs_cad_out
def test_every_clinch_nut_label_names_the_vendor_that_cuts_its_plate() -> None:
    """R4-BP fix check, R3-BP-10's label: fasteners.csv said SendCutSend installs P02's four nuts, and P02 is the one
    nut plate SendCutSend does not cut. The label, the BOM's vendor for the plate and section 3 now say one thing."""
    vendors = yaml.safe_load(bom.ITEMS.read_text())["custom_parts"]["vendors"]
    with bom.PARTS_CSV.open() as handle:
        parts = {row["id"]: row for row in csv.DictReader(handle)}
    with bom.FASTENERS_CSV.open() as handle:
        nuts = [row for row in csv.DictReader(handle) if "self-clinching nut" in row["fastener"]]
    table = [line.split("|") for line in _section("## 3. Getting the custom parts made").splitlines() if line.startswith("| ")]
    by_plate = {}
    for row in nuts:
        sku = row["fastener"].split(" self-clinching")[0]
        installer = re.search(r"installed by (\w+)", row["fastener"]).group(1)
        for use in row["used_for"].split("; "):
            plate = use.split(",")[0]
            by_plate[plate] = row["fastener"]
            cuts = bom.cut_vendor(parts[plate], vendors)["vendor"]
            assert installer == cuts, f"{plate} is cut by {cuts} and its nut row says {row['fastener']!r}"
            asked = [cells[4] for cells in table if cells[2].strip() == installer and re.search(rf"\b{plate}\b", cells[4])]
            assert any(sku in text for text in asked), f"section 3's {installer} rows do not ask for {sku} in {plate}"
    assert by_plate["P02"] == waist.NUT_XOMETRY and by_plate["S01"] == waist.NUT
    fallback = waist.NUT_XOMETRY.split("otherwise ")[1]
    xometry = next(cells[4] for cells in table if cells[2].strip() == "Xometry")
    assert fallback == "pressed in with the bench vise" and "press them in with the bench vise" in xometry
    assert "bench vise" in _items()["hand-tools"]["name"], "the fallback's tool is bought"


@pytest.mark.slow
@pytest.mark.cad
@needs_cad_out
def test_the_committed_fastener_list_is_what_the_cad_generates() -> None:
    """R4 batch 6 review: the label test reads the committed cad/out/fasteners.csv, so taking P02's Xometry label out
    of cad/torso.py left every test passing until the next export. Every fastener and its count, as
    cad.export.write_hardware_lists totals them, must be the committed file's."""
    from cad import assembly

    generated: dict[str, int] = {}
    for fastener in assembly.everything().fasteners:
        generated[fastener.spec] = generated.get(fastener.spec, 0) + fastener.count * (2 if fastener.sided else 1)
    with bom.FASTENERS_CSV.open() as handle:
        committed = {row["fastener"]: int(row["qty_on_robot"]) for row in csv.DictReader(handle)}
    assert committed == generated, "run uv run --frozen python -m cad.export --files"


def test_the_realsense_screws_are_computed_from_intels_insertion_limit() -> None:
    """R4-SN, CARBON-R4-3 & OPUS-R17-2: the D435i's screws are computed from Intel's 3.0 mm insertion limit in
    cad/lib/build.py. H02 prints D435I_RIB = 3.7 mm (3.2 mm net under the 0.5 mm pocket) under a single 0.5 mm
    DIN 125 M3 washer so caliper-sorted M3x6 screws (>= 6.0 mm) stay inside Intel's 3 mm limit at +js15 + MJF +
    washer tolerance, retain >= 2 full pitches at -MJF - washer tolerance, and keep MJF PA12 bearing within 25/30 MPa."""
    from cad import head
    from cad.lib import build as b

    built = head.head()
    spec = next(f.spec for f in built.fasteners if f.use == "RealSense D435i to H02")
    shell = next(part for part in built.parts if part.id == "H02")
    front = head.SHELL_X[1] - head.WALL
    back, height = front - head.D435I[0], head.D435I_Z0 + head.D435I[2] / 2
    ring = [b.cylinder((back - 6.0, 22.5, height), (back + 2.0, 22.5, height), d) for d in (6.0, 4.0)]
    rib = b.volume(shell.solid.intersect(head._pitched(ring[0].cut(ring[1])))) / (math.pi / 4.0 * (6.0**2 - 4.0**2))
    thread, limit = b.D435I_MOUNT
    computed = b.socket_head(
        thread,
        rib,
        limit,
        min_engagement_diameters=0.5,
        stack_tol=head.YOKE_MJF_TOL,
        min_full_pitches=2.0,
        sort_length=True,
        require_washer=True,
    )
    assert spec == computed
    assert computed.washers == 1, f"OPUS-R17-2: 3.7 mm MJF PA12 rib requires 1 DIN 125 washer, got {computed!r}"
    length = computed.length
    stack = rib + computed.washers * b.WASHER_THICKNESS[thread]
    tol = head.YOKE_MJF_TOL + computed.washers * b.WASHER_TOL[thread]
    entered = length - stack
    assert entered >= 0.5 * b.thread_diameter(thread) - 1e-6, f"{spec} enters {entered:.2f} mm"
    assert entered + b.length_tolerance(length) + tol <= limit - b.MIN_BOTTOM_GAP + 1e-6, (
        f"the longest {spec} on a thin rib+washer enters past Intel's {limit} mm"
    )
    min_full = (entered - tol) - b.POINT_PITCHES * b.PITCH[thread]
    assert min_full >= 2.0 * b.PITCH[thread] - 1e-6, f"worst-case full engagement {min_full:.2f} mm < 2P"
    guide = " ".join(_section("### Head (H01, H02)", "### ").split())
    assert f"{thread}x{length} socket heads on DIN 125 M3 washers" in guide, "the guide names washered M3x6 screws"
    assert f"{b.D435I_TORQUE} N·m" in guide, "docs/build.md's head section gives the RealSense screw torque"
