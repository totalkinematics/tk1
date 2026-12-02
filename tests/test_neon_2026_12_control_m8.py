"""Neon review 2026-12-02, M8: the IMU bridge's firmware and the parser of its packets.

reports.h kept `gyro_seen` once a gyro report had come, so with the gyro stopped and rotation vectors still coming,
the stale check's unsigned difference wrapped back under three periods every 71.6 minutes and the frozen gyro went out
again; a BNO085 reset kept its old gyro too. rc_input.h took a falling edge with no rising edge before it as a pulse,
so the first edge after boot could read "run". Parser.feed passed any finite quaternion: (0, 0, 0, 0) rotates
gravity to straight down and reads perfectly level."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from lowlevel import imu as link
from tests.test_bridge_rc import FIRMWARE, _compiler

STALE_ACROSS_A_WRAP = r"""
#include <stdio.h>
#include "reports.h"

int main(void) {
  const uint32_t period = 5000;
  Reports r = {{1, 0, 0, 0}, {0, 0, 0}, 0, false, false};
  reportGyro(&r, 1, 2, 3, 1000);
  unsigned long sent = 0, late = 0;
  /* the gyro stops; rotation vectors come every period for a whole micros() wrap and more */
  for (uint64_t t = 2000; t < 4294967296ull + 1000000ull; t += period) {
    reportRotation(&r, 1, 0, 0, 0);
    if (reportTake(&r, (uint32_t)t, period)) {
      sent++;
      if (t > 1000 + 3 * period) late++;
    }
  }
  printf("sent %lu\nlate %lu\n", sent, late);
  return 0;
}
"""

RESET = r"""
#include <stdio.h>
#include "reports.h"

int main(void) {
  const uint32_t period = 5000;
  Reports r = {{1, 0, 0, 0}, {0, 0, 0}, 0, false, false};
  reportGyro(&r, 1, 2, 3, 1000);
  reportReset(&r);  /* the sensor restarted: its reports must be enabled again and its old gyro is not current */
  reportRotation(&r, 1, 0, 0, 0);
  printf("after_reset %d\n", reportTake(&r, 1100, period));
  reportGyro(&r, 4, 5, 6, 1200);
  reportRotation(&r, 1, 0, 0, 0);
  printf("gyro_back %d\n", reportTake(&r, 1300, period));
  /* rotation vectors stop with the gyro; loop() expires the gyro every millisecond, so none slips through a wrap */
  for (uint64_t t = 2000; t < 4294967296ull + 2000ull; t += 1000) reportExpire(&r, (uint32_t)t, period);
  reportRotation(&r, 1, 0, 0, 0);
  printf("silent_wrap %d\n", reportTake(&r, 1200 + 1000, period));
  return 0;
}
"""

UNMATCHED_FALL = r"""
#include <stdio.h>
#include "rc_input.h"

int main(void) {
  RcInput rc = {0};
  rcEdge(&rc, false, 2000);  /* the first edge after boot is a fall: no pulse began */
  printf("boot_fall %d\n", rcRunning(&rc, 2100));
  rcEdge(&rc, true, 10000);
  rcEdge(&rc, false, 11900);
  printf("pulse %d\n", rcRunning(&rc, 12000));
  rcEdge(&rc, false, 13800);  /* a second fall with no rise between: not a new pulse */
  printf("width %u\n", (unsigned)rc.width);
  return 0;
}
"""


def run(source: str, tmp_path: Path, name: str) -> dict[str, int]:
    cc = _compiler()
    if cc is None:
        pytest.skip("no C compiler on this machine")
    path, program = tmp_path / f"{name}.c", tmp_path / name
    path.write_text(source)
    built = subprocess.run(
        [cc, "-std=c11", "-Wall", "-Werror", "-I", str(FIRMWARE), str(path), "-o", str(program)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    output = subprocess.run([str(program)], check=True, capture_output=True, text=True, timeout=120).stdout
    return {key: int(value) for key, value in (line.split() for line in output.splitlines())}


def test_a_stopped_gyro_never_goes_out_again_across_a_wrap(tmp_path: Path) -> None:
    results = run(STALE_ACROSS_A_WRAP, tmp_path, "stale")
    assert results["late"] == 0, f"the frozen gyro went out again after the wrap: {results}"


def test_a_sensor_reset_and_a_silent_wrap_drop_the_old_gyro(tmp_path: Path) -> None:
    results = run(RESET, tmp_path, "reset")
    assert results == {"after_reset": 0, "gyro_back": 1, "silent_wrap": 0}, results


def test_the_sketch_drops_the_gyro_on_a_reset_and_expires_it_in_loop() -> None:
    loop = (FIRMWARE / "imu_bridge.ino").read_text().split("void loop()", 1)[1]
    reset = loop[loop.index("bno.wasReset()") :]
    assert reset.index("reportReset(&reports)") < reset.index("enableReports()")
    assert "reportExpire(&reports, micros(), REPORT_US)" in loop


def test_a_fall_with_no_rise_before_it_is_not_a_pulse(tmp_path: Path) -> None:
    results = run(UNMATCHED_FALL, tmp_path, "rc")
    assert results["boot_fall"] == 0, "the first edge after boot read run"
    assert results["pulse"] == 1 and results["width"] == 1900, results


def packet(quaternion: tuple[float, float, float, float]) -> bytes:
    return link.encode(link.Packet(1, False, True, quaternion, (0.0, 0.0, 0.0)))


@pytest.mark.parametrize("quaternion", [(0.0, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0), (0.7, 0.0, 0.0, 0.0)])
def test_a_quaternion_that_is_not_a_rotation_is_dropped(quaternion) -> None:
    parser = link.Parser()
    assert parser.feed(packet(quaternion)) == [] and parser.dropped == 1


def test_a_rotation_with_float_rounding_passes() -> None:
    parser = link.Parser()
    (got,) = parser.feed(packet((0.99, 0.1, 0.0, 0.0)))  # norm squared 0.99: inside 0.05
    assert got.quaternion[0] == pytest.approx(0.99) and parser.dropped == 0


def test_the_imu_log_counts_the_run_flag_for_the_boot_check() -> None:
    from sysid import bench

    samples = [(0.005 * i, link.Packet(i, False, i < 3, (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))) for i in range(10)]
    assert "run flag set in 3" in bench.imu_summary(samples, 0, [(t, 1) for t, _ in samples])


def test_level_trim_refuses_a_reading_with_no_direction() -> None:
    with pytest.raises(ValueError, match="no direction"):
        link.level_trim((0.0, 0.0, 0.0))
