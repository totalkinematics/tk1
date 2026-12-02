"""Neon review 2026-12-02, C9: starting one daemon unit stopped another.

tk1-timing.service declared `Conflicts=tk1-daemon.service`, and the harness unit `Conflicts=tk1-daemon.service
tk1-timing.service`. Conflicts does not refuse: starting the unit stops the other, so `systemctl start tk1-timing` (or
the harness) beside a running tk1-daemon sent it SIGTERM, a 2 s damp and every joint limp. Dropping Conflicts alone
would trade that for a quiet failure: the daemon refuses a taken port, but systemd has already reported the start done,
so `systemctl start tk1-daemon` with the harness still up would leave the tilt-blind harness daemon running unnoticed.
Each unit now runs the daemon's own port check before it starts, and fails the start, loudly, while any daemon runs.
"""

from __future__ import annotations

import sys

import pytest

from lowlevel import daemon
from tests.test_timing_check import DAEMON, unit

UNITS = ("tk1-daemon.service", "tk1-daemon-harness.service", "tk1-timing.service")


def test_no_unit_stops_another_when_it_starts() -> None:
    for name in UNITS:
        assert "Conflicts" not in unit(name)["Unit"], f"{name}: starting it would SIGTERM a running daemon"


def test_every_unit_refuses_to_start_while_a_daemon_runs() -> None:
    for name in UNITS:
        assert unit(name)["Service"]["ExecStartPre"] == f"{DAEMON} --refuse-if-running", name


def _main(monkeypatch, port: int) -> None:
    monkeypatch.setattr(sys, "argv", ["lowlevel.daemon", "--refuse-if-running", "--port", str(port)])
    daemon.main()


def test_the_check_fails_naming_the_daemon_while_the_port_is_held(monkeypatch) -> None:
    server = daemon.Server(None, port=0)
    try:
        with pytest.raises(SystemExit, match="already running") as refused:
            _main(monkeypatch, server.server_address[1])
        assert refused.value.code != 0
    finally:
        server.server_close()


def test_the_check_passes_and_leaves_the_port_free_when_no_daemon_runs(monkeypatch) -> None:
    probe = daemon.Server(None, port=0)
    port = probe.server_address[1]
    probe.server_close()
    _main(monkeypatch, port)
    daemon.Server(None, port=port).server_close()  # the check let go of it
