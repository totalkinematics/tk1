"""What the 2026-12-02 check of the skills, simulation and grip code found (CRS-1 to CRS-9)."""

from __future__ import annotations

import re

import pytest

from kinebench.episode import Episode
from kinebench.tasks import TASKS, _pick, _place
from lowlevel.client import SteppingLink
from lowlevel.daemon import Daemon
from lowlevel.policy import DEFAULT_POLICY, OnnxPolicy
from sim.model import Prop
from sim.world import SimRobot
from skills.phone import SimPhone
from skills.robot import OBSTACLE_DISTANCE, Robot
from skills.vision import LinkCameras
from spec.robot import DIMENSIONS

TOE = DIMENSIONS.foot_toe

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
        sim = daemon.hardware
        sim.data.qfrc_applied[sim.model.joint("left_gripper").dofadr[0]] = 8.0 * 0.03  # the servo's kp: 0.03 rad off
        daemon.call("set_servos", {"angles": {"left_gripper": GRIP_CLOSED}})
        # As the jaws start to close: a jaw resting at its target holds nothing, and set_held refuses it (Neon review 2026-12-02, M11)
        assert daemon.call("set_held", {"side": "left", "width": 0.05})["ok"]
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


def _legs(*props: Prop, phone: bool = True):
    sim = SimRobot(props=props)
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    link = SteppingLink(daemon)
    robot = Robot(link, LinkCameras(link), SimPhone(link) if phone else None)
    assert robot.stand().ok
    return sim, daemon, robot


@pytest.mark.parametrize("phone", [True, False])
def test_a_walk_up_to_the_work_table_ends_where_pick_reaches_it(phone: bool) -> None:  # CRS-2, RR5
    """KineBench's pick stands with the table's edge 0.041 m past the toes. walk_to stopped for anything that would lie
    within 0.1 m past the toes at the walk's end, and its walks ended 5 to 8 cm short: told to walk up to that stance
    it stopped 0.33 m short, and nothing on the table was in reach."""
    top, edge = 0.55, TOE + 0.6  # the table's front face 0.6 m past the toes
    table = Prop("table", "box", (0.2, 0.35, top / 2), (edge + 0.2, 0.0, top / 2), 20.0, fixed=True)
    block = Prop("block", "box", (0.015, 0.015, 0.03), (edge + 0.07, 0.12, top + 0.03), 0.15)
    sim, daemon, robot = _legs(table, block, phone=phone)
    try:
        walked = robot.walk_to(0.6 - 0.041)
        assert walked.ok, walked.detail
        gap = edge - (float(sim.base_position()[0]) + TOE)
        assert 0.02 < gap < 0.07, f"toes {gap:.3f} m from the table's edge"
        base, turn = sim.base_position(), sim.data.body("base").xmat.reshape(3, 3)
        x, y, z = turn.T @ (sim.prop_position("block") - base)
        picked = robot.pick(float(x), float(y), float(z), width=0.03)
        assert picked.ok, picked.detail
    finally:
        daemon.stop()
        sim.close()


@pytest.mark.parametrize(
    ("size", "y", "walk", "gap"),
    [((0.1, 0.3, 0.05), 0.0, 1.0, 0.08), ((0.13, 0.05, 0.04), 0.08, 1.0, 0.08), ((0.1, 0.3, 0.05), 0.0, 0.5, 0.041)],
)
@pytest.mark.parametrize("phone", [True, False])
def test_a_low_thing_just_past_the_goal_stops_the_walk_untouched(
    size, y: float, walk: float, gap: float, phone: bool
) -> None:  # RR1
    """A box or a shoe 4 to 8 cm past where the toes are asked to end: with the 2 cm line that lets a walk reach a table
    kept for everything, the walk ran 5 to 8 cm long, a foot struck the thing and walk_to answered success. From full
    tilt the camera loses a thing this low 0.14 m before the toes."""
    face = TOE + walk + gap
    thing = Prop("thing", "box", size, (face + size[0], y, size[2]), 10.0, fixed=True)
    sim, daemon, robot = _legs(thing, phone=phone)
    model, data, body, touched, step = sim.model, sim.data, sim.model.body("thing").id, set(), daemon.step

    def watched(n: int = 1) -> None:
        for _ in range(n):
            step(1)
            for contact in data.contact[: data.ncon]:
                pair = (model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2])
                if body in pair and contact.dist < 0:
                    touched.add(model.body(pair[0] if pair[1] == body else pair[1]).name)

    daemon.step = watched
    try:
        walked = robot.walk_to(walk)
        daemon.step(250)
    finally:
        daemon.stop()
        sim.close()
    assert not touched, f"{sorted(touched)} touched it; walk_to said: {walked.detail}"
    assert not walked.ok and "ahead of its toes" in walked.detail, walked.detail


@pytest.mark.parametrize("phone", [True, False])
@pytest.mark.parametrize("gap", [0.3, 0.8])
def test_a_slab_at_head_height_stops_the_walk_short_of_it(gap: float, phone: bool) -> None:  # CRS-3
    """A workbench, a shelf or the hoist's cross-member 0.97 to 1.0 m up: from full tilt the depth camera never sees it,
    and the robot walked 1.5 m through it."""
    slab = Prop("slab", "box", (0.3, 0.6, 0.015), (TOE + gap + 0.3, 0.0, 0.985), 20.0, fixed=True)
    sim, daemon, robot = _legs(slab, phone=phone)
    try:
        start = float(sim.base_position()[0])
        walked = robot.walk_to(1.5)
        short = gap - (float(sim.base_position()[0]) - start)
    finally:
        daemon.stop()
        sim.close()
    said = re.search(r"something is ([0-9.]+) m ahead of its toes", walked.detail)
    assert not walked.ok and said and float(said[1]) <= OBSTACLE_DISTANCE + 0.01, walked.detail
    assert min(gap, 0.3) - 0.05 < short, f"its toes came to rest {short:.2f} m from the slab's edge"


def test_a_stall_mid_walk_counts_what_the_legs_walked_in_the_velocity_hold() -> None:  # CRS-9
    """The daemon holds a velocity request 0.5 s. A walk whose client hung longer than that counted the zero it read once
    the hold had lapsed, not the 0.15 m the legs walked in it: a 1 m walk without the phone ended 0.15 to 0.23 m long."""
    sim = SimRobot()
    daemon = Daemon(sim, OnnxPolicy(DEFAULT_POLICY))
    daemon.start(threaded=False)
    stall: list[float] = []

    class Stalling(SteppingLink):
        def call(self, method: str, **params):
            if method == "status" and len(stall) == 1 and daemon.hardware.now() > stall[0]:
                stall.append(daemon.hardware.now())
                daemon.step(round(1.0 / daemon.loop.dt))  # the skill's link hangs 1 s, twice the hold
            return super().call(method, **params)

    robot = Robot(Stalling(daemon))
    try:
        assert robot.stand().ok
        stall.append(daemon.hardware.now() + 2.0)  # at full speed
        start = float(sim.base_position()[0])
        walked = robot.walk_to(1.0)
        over = float(sim.base_position()[0]) - start - 1.0
    finally:
        daemon.stop()
        sim.close()
    assert len(stall) == 2 and walked.ok, walked.detail
    assert abs(over) < 0.08, f"ended {over:+.2f} m from its goal"
