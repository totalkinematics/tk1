"""What the 2026-12-02 check of the skills, simulation and grip code found (CRS-1 to CRS-9)."""

from __future__ import annotations

import pytest

from kinebench.episode import Episode
from kinebench.tasks import TASKS, _pick, _place
from lowlevel.daemon import Daemon
from sim.world import SimRobot

pytestmark = pytest.mark.slow


def test_the_daemon_keeps_an_object_whose_jaws_crept_toward_their_target() -> None:  # CRS-1
    from lowlevel.control import DROP_SECONDS, GRIP_REACHED
    from skills.robot import GRIP_CLOSED, GRIP_OPEN, grip_holds
    from spec.robot import STAND

    assert grip_holds(1.0 + GRIP_REACHED, 1.0) and not grip_holds(1.0 + 0.9 * GRIP_REACHED, 1.0), "one line for both"
    daemon = Daemon(SimRobot(body=STAND), policy=None, balancing=False)
    daemon.start(threaded=False)
    try:
        daemon.step(2)
        assert daemon.call("stand", {})["ok"]
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_OPEN}})
        daemon.step(250)
        assert daemon.call("set_held", {"side": "left", "width": 0.05})["ok"]
        sim = daemon.hardware
        sim.data.qfrc_applied[sim.model.joint("left_gripper").dofadr[0]] = 8.0 * 0.03  # the servo's kp: 0.03 rad off
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_CLOSED}})
        daemon.step(round(0.6 * 250 + 4 * DROP_SECONDS * 250))  # the jaws take about 0.6 s to close
        off = sim.servo_angles()["left_gripper"] - GRIP_CLOSED
        assert 0.02 < off < 0.04, off
        assert daemon.call("status", {})["dropped"] == [], f"jaws {off:.3f} rad off their target still hold something"
    finally:
        daemon.stop()


@pytest.mark.parametrize(("seed", "think"), [(4, 4.0), (4, 8.0), (0, 8.0)])
def test_an_object_stays_in_the_hand_while_the_model_thinks_before_place(seed: int, think: float) -> None:  # CRS-1
    """KineBench charges a model's thinking to the robot's clock. The jaws crept into the simulated object as it slid
    out under the soft contacts' friction, and the drop line sat inside that creep: a can was called dropped 3 s after
    pick and a bottle 6 s after, both still in the hand, and place refused them."""
    task = TASKS["place-on-pad"]
    episode = Episode(task, seed)
    try:
        item, pad = episode.setup.truth["item"], episode.setup.truth["pad"]
        episode.call("stand", {})
        _pick(episode, item)
        assert "holding it" in episode.calls[-1].reply, episode.calls[-1].reply
        episode.think(think)
        _place(episode, item, pad)
        score = task.score(episode)
    finally:
        episode.close()
    assert score.success, (episode.calls[-1].reply, score.detail)


def test_an_object_taken_out_of_the_jaws_is_reported_dropped() -> None:  # CRS-1
    task = TASKS["place-on-pad"]
    episode = Episode(task, seed=4)
    try:
        item, pad = episode.setup.truth["item"], episode.setup.truth["pad"]
        episode.call("stand", {})
        _pick(episode, item)
        side = "left" if "left hand" in episode.calls[-1].reply else "right"
        model, data = episode.sim.model, episode.sim.data
        joint = model.body(item.name).jntadr[0]
        data.qpos[model.jnt_qposadr[joint] : model.jnt_qposadr[joint] + 3] = (1.0, 0.0, 0.1)  # out of the hand
        data.qvel[model.jnt_dofadr[joint] : model.jnt_dofadr[joint] + 6] = 0.0
        episode.think(1.0)
        status = episode.robot.status()
        _place(episode, item, pad)
        reply = episode.calls[-1].reply
    finally:
        episode.close()
    assert status["dropped"] == [side] and side not in status["held"] and side not in status["payload"], status
    assert f"the {side} hand dropped it" in reply, reply
