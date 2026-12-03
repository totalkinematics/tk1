"""Neon review 2026-12-02, M11 (the daemon's part): the dropped-object watch could be blinded for good.

set_held records the jaw's angle as the contact, and the watch calls a hand empty when its target is below that
contact and the jaw has reached it. A jaw already resting at its closing target when set_held came (closed on air,
or an object that slipped first) gave a contact at the target, so no target was ever below it: the hand stayed held,
and its payload stayed in the arm's feed-forward. set_held also recorded held before reading the jaw, so a read that
raised left a held hand with no contact, never watched; and a jaw not read yet at set_held was never watched."""

from __future__ import annotations

import pytest

from lowlevel.control import DROP_SECONDS, GRIP_REACHED
from lowlevel.daemon import Daemon
from sim.world import SimRobot
from spec.robot import CONTROL_RATE_HZ, STAND

CLOSED = 0.05


@pytest.fixture
def daemon():
    sim = SimRobot(body=STAND)
    daemon = Daemon(sim, policy=None, balancing=False)
    daemon.start(threaded=False)
    daemon.loop.targets.servos["left_gripper"] = CLOSED  # the skill closed the hand
    yield daemon
    daemon.stop()


def _reads(daemon: Daemon, angles) -> None:
    daemon.hardware.servo_angles = angles


def _watch(daemon: Daemon) -> None:
    daemon.step(round(2 * DROP_SECONDS * CONTROL_RATE_HZ))


def test_a_jaw_already_at_its_closing_target_is_not_recorded_as_holding(daemon) -> None:
    _reads(daemon, lambda: {"left_gripper": CLOSED - 0.5 * GRIP_REACHED})  # one count past its goal: closed on air
    reply = daemon.call("set_held", {"side": "left", "width": 0.04})
    _watch(daemon)
    assert not reply["ok"] and "holds nothing" in reply["reason"], reply
    assert daemon.loop.targets.held == {}


def test_a_jaw_read_that_raises_records_nothing(daemon) -> None:
    def broken():
        raise OSError("servo bus gone")

    _reads(daemon, broken)
    with pytest.raises(OSError):
        daemon.loop.set_held("left", 0.04)
    assert daemon.loop.targets.held == {}, "held with no contact: never watched"


def test_a_jaw_read_only_after_set_held_is_still_watched(daemon) -> None:
    _reads(daemon, dict)  # the servo driver has read nothing yet
    assert daemon.call("set_held", {"side": "left", "width": 0.04})["ok"]
    _reads(daemon, lambda: {"left_gripper": CLOSED + 0.5 * GRIP_REACHED})  # then: at its target, empty
    _watch(daemon)
    assert daemon.loop.targets.held == {} and daemon.loop.dropped == {"left"}


def test_a_jaw_on_an_object_stays_held(daemon) -> None:
    _reads(daemon, lambda: {"left_gripper": 0.3})
    assert daemon.call("set_held", {"side": "left", "width": 0.04})["ok"]
    _watch(daemon)
    assert daemon.loop.targets.held == {"left": 0.04} and not daemon.loop.dropped

