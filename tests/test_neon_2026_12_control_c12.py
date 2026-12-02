"""Neon review 2026-12-02, C12: the daemon's unit kept `[Install] WantedBy=multi-user.target` from its first commit
while its comment says never to enable it at boot. With the section, `systemctl enable tk1-daemon` succeeds and the
robot comes alive at power-on with nobody next to it; without it, systemd refuses the enable. The daemon's user is the
owner's decision 2 (2026-12-01)."""

from __future__ import annotations

from tests.test_timing_check import unit


def test_no_daemon_unit_can_be_enabled_at_boot() -> None:
    for name in ("tk1-daemon.service", "tk1-daemon-harness.service", "tk1-timing.service"):
        assert "Install" not in unit(name), f"{name}: systemctl enable would start it at every boot"
