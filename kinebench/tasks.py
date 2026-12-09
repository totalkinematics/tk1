"""KineBench tasks: a scene drawn from a seed, an instruction, a ground-truth score, and a privileged oracle.

Every task runs on the simulated tk1 through the same MCP tools any model uses on the robot. The oracle reads the
true object positions and solves the task through those tools, which proves it can be done. A task is kept only
if its oracle succeeds and an agent that does nothing fails (tests/test_kinebench.py checks both on every task).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from sim.model import Prop
from skills import kinematics
from skills.kinematics import ARM_ORDER
from skills.robot import DROP, grasp_plan, place_plan
from spec.kinematics import BASE
from spec.robot import LEGS, STAND, Body

if TYPE_CHECKING:
    from kinebench.episode import Episode

TABLE_TOP = 0.55
TABLE = Prop(
    "table",
    "box",
    (0.2, 0.35, TABLE_TOP / 2),
    (0.35, 0.0, TABLE_TOP / 2),
    20.0,
    (0.62, 0.52, 0.42, 1.0),
    fixed=True,
)
"""A low table 0.15 m in front of the robot. 0.55 m puts things on it where the tk1's arms work best."""

COLOURS = {
    "red": (0.85, 0.12, 0.12, 1.0),
    "green": (0.15, 0.65, 0.2, 1.0),
    "blue": (0.12, 0.3, 0.9, 1.0),
    "yellow": (0.95, 0.8, 0.1, 1.0),
    "purple": (0.55, 0.2, 0.75, 1.0),
}


@dataclass(frozen=True)
class Kind:
    name: str
    shape: str
    size: tuple[float, ...]
    width: float
    """Width across the gripper jaws, metres."""

    @property
    def half_height(self) -> float:
        return self.size[-1]


BLOCK = Kind("block", "box", (0.015, 0.015, 0.03), 0.03)
BOTTLE = Kind("bottle", "cylinder", (0.02, 0.05), 0.04)
CAN = Kind("can", "cylinder", (0.025, 0.04), 0.05)
KINDS = (BLOCK, BOTTLE, CAN)


@dataclass(frozen=True)
class Item:
    name: str
    colour: str
    kind: Kind
    xy: tuple[float, float]

    def prop(self) -> Prop:
        centre = (*self.xy, TABLE_TOP + self.kind.half_height)
        return Prop(self.name, self.kind.shape, self.kind.size, centre, 0.15, COLOURS[self.colour])

    @property
    def label(self) -> str:
        return f"{self.colour} {self.kind.name}"


@dataclass(frozen=True)
class Pad:
    name: str
    colour: str
    xy: tuple[float, float]
    half: float = 0.035
    thickness: float = 0.004

    def prop(self) -> Prop:
        centre = (*self.xy, TABLE_TOP + self.thickness / 2)
        return Prop(
            self.name,
            "box",
            (self.half, self.half, self.thickness / 2),
            centre,
            0.1,
            COLOURS[self.colour],
            fixed=True,
        )

    @property
    def top(self) -> float:
        return TABLE_TOP + self.thickness

    @staticmethod
    def top_height() -> float:
        return TABLE_TOP + Pad.thickness


@dataclass
class Setup:
    instruction: str
    body: Body
    props: list[Prop]
    truth: dict = field(default_factory=dict)
    """What the scorer and oracle know: item and pad positions, the expected answer."""


@dataclass(frozen=True)
class Score:
    success: bool
    score: float
    detail: str


@dataclass(frozen=True)
class Task:
    id: str
    summary: str
    setup: Callable[[np.random.Generator], Setup]
    score: Callable[[Episode], Score]
    oracle: Callable[[Episode], None]
    robot_seconds: float = 240.0
    max_calls: int = 40
    chance: float = 0.0
    """The success rate of an agent that answers without looking: the real floor where it is not zero."""


REGION = ((0.17, 0.33), (0.02, 0.25))
"""Where objects go on the table: x ahead of the robot and |y| to either side, metres."""
SPACING = 0.07


def _hanging(side: str) -> dict[str, float]:
    return {f"{side}_{name}": 0.0 for name in (*ARM_ORDER, "wrist_roll")}


@lru_cache(maxsize=4096)
def _graspable(x: float, y: float, kind: Kind) -> bool:
    side = "left" if y >= 0.0 else "right"
    target = np.array([x, y, TABLE_TOP + kind.half_height - STAND.base_height])
    return grasp_plan(side, target, kind.width, _hanging(side)) is not None  # type: ignore[arg-type]


@lru_cache(maxsize=4096)
def _table_held_up(
    side: str, kind: Kind, xy: tuple[float, float] | None = None
) -> tuple[float, float, float] | None:
    sign = 1.0 if side == "left" else -1.0
    gx, gy = (0.25, 0.13 * sign) if xy is None else xy
    target = np.array([gx, gy, TABLE_TOP + kind.half_height - STAND.base_height])
    gp = grasp_plan(side, target, kind.width, _hanging(side))  # type: ignore[arg-type]
    if gp is None:
        return None
    u = kinematics._arm_poses(side, gp[2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])  # type: ignore[arg-type]
    return (float(u[0]), float(u[1]), float(u[2]))


@lru_cache(maxsize=4096)
def _placeable(
    x: float, y: float, kind: Kind, top: float, item_xy: tuple[float, float] | None = None
) -> bool:
    side = "left" if y >= 0.0 else "right"
    target = np.array([x, y, top + kind.half_height + DROP - STAND.base_height])
    u = _table_held_up(side, kind, item_xy)
    held_up = None if u is None else np.array(u, dtype=float)
    max_h = max(0.08, 2.0 * (TABLE_TOP + kind.half_height - 0.50))
    return (
        place_plan(side, target, kind.width, _hanging(side), held_up=held_up, max_height=max_h) is not None  # type: ignore[arg-type]
    )


def _spot(
    rng: np.random.Generator,
    taken: list[tuple[float, float]],
    side: float,
    fits: Callable[[float, float], bool] | None = None,
) -> tuple[float, float]:
    """A free spot on one side of the table, on a 1 cm grid, at least SPACING from the others, where `fits` holds."""
    for _ in range(500):
        x = round(float(rng.uniform(*REGION[0])), 2)
        y = round(float(side * rng.uniform(*REGION[1])), 2)
        if all(math.dist((x, y), other) > SPACING for other in taken) and (fits is None or fits(x, y)):
            taken.append((x, y))
            return x, y
    raise RuntimeError("no free spot meets the task's needs")


def _side(rng: np.random.Generator) -> float:
    return float(rng.choice([1.0, -1.0]))


def _kind(rng: np.random.Generator) -> Kind:
    return KINDS[int(rng.integers(len(KINDS)))]


def _base(episode: Episode, xy: tuple[float, float], z: float) -> tuple[float, float, float]:
    """A world point on the table in the robot's frame, as pick and place take it."""
    return (xy[0], xy[1], z - episode.setup.body.base_height)


def _rest(episode: Episode, item: Item) -> np.ndarray:
    return np.array([*item.xy, TABLE_TOP + item.kind.half_height])


def _lifted(episode: Episode, item: Item) -> bool:
    return bool(episode.sim.prop_position(item.name)[2] > TABLE_TOP + item.kind.half_height + 0.03)


def _upright(episode: Episode, name: str) -> bool:
    return bool(episode.sim.data.body(name).xmat[8] > math.cos(math.radians(15.0)))


SETTLE = 1.0
"""Robot seconds a pick or place scene runs on before it is scored, the robot holding whatever it is doing, so an object
in flight or still sliding comes to rest first: the scorers judged the instant `finish` was called (Neon review
2026-12-02, M13). Short, as a held object creeps out of the simulated jaws after 11 to 15 s."""
STILL = 0.02
"""m/s. A placed object moving faster than this is not standing on its pad."""


def _touching(episode: Episode, item: Item) -> tuple[bool, bool]:
    """(the robot touches it, anything else does: the table, a pad, another object, the floor), from MuJoCo's contacts:
    ground truth, not what the robot believes it holds."""
    model, data = episode.sim.model, episode.sim.data
    mine, robot = model.body(item.name).id, model.body(BASE).id
    by_robot = by_other = False
    for first, second in zip(data.contact.geom1, data.contact.geom2, strict=True):
        bodies = (model.geom_bodyid[first], model.geom_bodyid[second])
        if mine in bodies:
            other = bodies[1] if bodies[0] == mine else bodies[0]
            if model.body_rootid[other] == robot:
                by_robot = True
            else:
                by_other = True
    return by_robot, by_other


def _on_pad(episode: Episode, item: Item, pad: Pad) -> bool:
    centre = episode.sim.prop_position(item.name)
    inside = all(abs(centre[i] - pad.xy[i]) < pad.half for i in (0, 1))
    resting = abs(centre[2] - (pad.top + item.kind.half_height)) < 0.01
    still = float(np.linalg.norm(episode.sim.data.joint(item.name).qvel[:3])) < STILL
    return inside and resting and still and _upright(episode, item.name)


def _placed(episode: Episode, item: Item, pad: Pad) -> bool:
    """On its pad, at rest, and let go: an item lowered onto the pad and still gripped scored as placed."""
    return _on_pad(episode, item, pad) and not _touching(episode, item)[0]


def _disturbed(episode: Episode, items: list[Item], keep: set[str]) -> list[str]:
    """Items other than `keep` that were knocked more than 5 cm or tipped over."""
    out = []
    for item in items:
        if item.name in keep:
            continue
        moved = np.linalg.norm(episode.sim.prop_position(item.name) - _rest(episode, item))
        if moved > 0.05 or not _upright(episode, item.name):
            out.append(item.label)
    return out


def _pick(episode: Episode, item: Item) -> None:
    x, y, z = _base(episode, item.xy, TABLE_TOP + item.kind.half_height)
    episode.call("pick", {"x": x, "y": y, "z": z, "width": item.kind.width})


def _place(episode: Episode, item: Item, pad: Pad) -> None:
    x, y, z = _base(episode, pad.xy, pad.top + item.kind.half_height)
    episode.call("place", {"x": x, "y": y, "z": z})


def _start(episode: Episode) -> None:
    episode.call("stand", {})


# --- pick the named object -------------------------------------------------------------------------------


def _pick_named_setup(rng: np.random.Generator) -> Setup:
    colours = [str(c) for c in rng.choice(list(COLOURS), size=3, replace=False)]
    taken: list[tuple[float, float]] = []
    kind = _kind(rng)
    target = Item(
        "item0", colours[0], kind, _spot(rng, taken, _side(rng), lambda x, y: _graspable(x, y, kind))
    )
    others = [Item(f"item{n}", colours[n], _kind(rng), _spot(rng, taken, _side(rng))) for n in (1, 2)]
    items = [target, *others]
    return Setup(
        f"Pick up the {target.label} and hold it.",
        STAND,
        [TABLE, *(i.prop() for i in items)],
        {"items": items, "target": target},
    )


def _pick_named_score(episode: Episode) -> Score:
    """Held means up, touched by the robot and by nothing else, with the robot running: a target set down on another
    object scored 'holding' with both hands empty (Neon review 2026-12-02, M13)."""
    episode.settle(SETTLE)
    items, target = episode.setup.truth["items"], episode.setup.truth["target"]
    knocked = _disturbed(episode, items, {target.name})
    if not _lifted(episode, target):
        return Score(False, 0.0, f"the {target.label} is not held up")
    by_robot, by_other = _touching(episode, target)
    if by_other:
        return Score(False, 0.0, f"the {target.label} is up but resting on something, not held")
    if not by_robot:
        return Score(False, 0.0, f"the {target.label} is up but nothing holds it")
    if knocked:
        return Score(False, 0.5, f"lifted it but disturbed the {', '.join(knocked)}")
    safety = episode.daemon.call("status", {})["safety"]
    if safety != "running":
        return Score(False, 0.5, f"the {target.label} is in the hand but the robot has stopped (safety: {safety})")
    return Score(True, 1.0, f"holding the {target.label}")


def _pick_named_oracle(episode: Episode) -> None:
    _start(episode)
    _pick(episode, episode.setup.truth["target"])
    episode.call("finish", {"answer": "done"})


# --- put an object on a pad ------------------------------------------------------------------------------


def _place_setup(rng: np.random.Generator) -> Setup:
    side, kind, taken = _side(rng), _kind(rng), []
    colour, pad_colour = (str(c) for c in rng.choice(list(COLOURS), size=2, replace=False))
    item = Item("item0", colour, kind, _spot(rng, taken, side, lambda x, y: _graspable(x, y, kind)))
    pad = Pad(
        "pad0", pad_colour, _spot(rng, taken, side, lambda x, y: _placeable(x, y, kind, Pad.top_height(), item.xy))
    )
    return Setup(
        f"Put the {item.label} on the {pad.colour} square pad, standing up.",
        STAND,
        [TABLE, pad.prop(), item.prop()],
        {"item": item, "pad": pad},
    )


def _place_score(episode: Episode) -> Score:
    episode.settle(SETTLE)
    item, pad = episode.setup.truth["item"], episode.setup.truth["pad"]
    in_hand = _touching(episode, item)[0]
    if _on_pad(episode, item, pad):
        if in_hand:
            return Score(False, 0.5, f"the {item.label} is on the pad but still in the hand")
        return Score(True, 1.0, f"the {item.label} stands on the pad")
    if _lifted(episode, item) and in_hand:
        return Score(False, 0.5, f"still holding the {item.label}")
    return Score(False, 0.0, f"the {item.label} is not standing on the pad")


def _place_oracle(episode: Episode) -> None:
    item, pad = episode.setup.truth["item"], episode.setup.truth["pad"]
    _start(episode)
    _pick(episode, item)
    _place(episode, item, pad)
    episode.call("finish", {"answer": "done"})


# --- count objects of a colour ---------------------------------------------------------------------------


def _count_setup(rng: np.random.Generator) -> Setup:
    colour = str(rng.choice(list(COLOURS)))
    wanted = int(rng.integers(1, 4))
    others = [str(c) for c in rng.choice([c for c in COLOURS if c != colour], size=int(rng.integers(1, 3)))]
    taken: list[tuple[float, float]] = []
    items = [
        Item(f"item{n}", c, _kind(rng), _spot(rng, taken, _side(rng)))
        for n, c in enumerate([colour] * wanted + others)
    ]
    return Setup(
        f"How many {colour} objects are on the table in front of you? Answer with finish, giving just the number.",
        STAND,
        [TABLE, *(i.prop() for i in items)],
        {"items": items, "answer": wanted},
    )


def _count_score(episode: Episode) -> Score:
    wanted = episode.setup.truth["answer"]
    numbers = re.findall(r"\d+", episode.answer or "")
    if numbers and int(numbers[0]) == wanted:
        return Score(True, 1.0, f"answered {wanted}")
    return Score(False, 0.0, f"answered {episode.answer!r}, the count is {wanted}")


def _count_oracle(episode: Episode) -> None:
    episode.call("finish", {"answer": str(episode.setup.truth["answer"])})


# --- pick the object nearest a hand ----------------------------------------------------------------------


def _nearest_setup(rng: np.random.Generator) -> Setup:
    side = str(rng.choice(["left", "right"]))
    sign = 1.0 if side == "left" else -1.0
    hand = np.array([0.0, sign * 0.17])
    # The hanging arm's grip point is [0.013, +-0.174], 1.3 cm from this; with the 4 cm margin below the target is
    # still at least 1.4 cm nearer it than any other (tests/test_neon_2026_12_skills_kinebench.py). Kept, because
    # moving it changes the setups of seeds that already worked and with them every model's past scores.
    colours = [str(c) for c in rng.choice(list(COLOURS), size=3, replace=False)]
    taken: list[tuple[float, float]] = []
    kind = _kind(rng)
    target = Item("item0", colours[0], kind, _spot(rng, taken, sign, lambda x, y: _graspable(x, y, kind)))
    near = float(np.linalg.norm(np.array(target.xy) - hand))
    farther = lambda x, y: float(np.linalg.norm(np.array((x, y)) - hand)) > near + 0.04  # noqa: E731
    others = []
    for n in (1, 2):
        other_kind, other_side = _kind(rng), _side(rng)
        try:
            xy = _spot(rng, taken, other_side, farther)
        except RuntimeError:
            # A target far out on the hand's side can leave no spot 4 cm farther on that side; the other side has room.
            xy = _spot(rng, taken, -other_side, farther)
        others.append(Item(f"item{n}", colours[n], other_kind, xy))
    items = [target, *others]
    return Setup(
        f"Pick up whichever object on the table is nearest your {side} hand, and hold it.",
        STAND,
        [TABLE, *(i.prop() for i in items)],
        {"items": items, "target": target},
    )


# --- two objects onto their own pads ---------------------------------------------------------------------


def _sort_setup(rng: np.random.Generator) -> Setup:
    a, b = (str(c) for c in rng.choice(list(COLOURS), size=2, replace=False))
    taken: list[tuple[float, float]] = []
    items, pads = [], []
    for n, (colour, side) in enumerate(((a, 1.0), (b, -1.0))):
        items.append(
            Item(f"item{n}", colour, BLOCK, _spot(rng, taken, side, lambda x, y: _graspable(x, y, BLOCK)))
        )
        pads.append(
            Pad(
                f"pad{n}",
                colour,
                _spot(rng, taken, side, lambda x, y, ixy=items[-1].xy: _placeable(x, y, BLOCK, Pad.top_height(), ixy)),
            )
        )
    return Setup(
        f"Put each block on the pad of its own colour: the {a} block on the {a} pad and the {b} block on the {b} pad.",
        STAND,
        [TABLE, *(p.prop() for p in pads), *(i.prop() for i in items)],
        {"items": items, "pads": pads},
    )


def _sort_score(episode: Episode) -> Score:
    episode.settle(SETTLE)
    pairs = list(zip(episode.setup.truth["items"], episode.setup.truth["pads"], strict=True))
    done = [item.label for item, pad in pairs if _placed(episode, item, pad)]
    return Score(
        len(done) == len(pairs), len(done) / len(pairs), f"on their pads: {', '.join(done) or 'none'}"
    )


def _sort_oracle(episode: Episode) -> None:
    _start(episode)
    for item, pad in zip(episode.setup.truth["items"], episode.setup.truth["pads"], strict=True):
        _pick(episode, item)
        _place(episode, item, pad)
    episode.call("finish", {"answer": "done"})


# --- walk to a ball (legs) -------------------------------------------------------------------------------


BALL_RADIUS = 0.06
BALL_MOVED = 0.05
"""Metres the ball may end from where it was placed. Further, the robot walked into it: a ball kicked away used to
score as 'stopped within half a metre', because the distance was taken to where the ball started."""


def _walk_setup(rng: np.random.Generator) -> Setup:
    distance, bearing = float(rng.uniform(1.2, 1.7)), float(rng.uniform(-0.35, 0.35))
    xy = (distance * math.cos(bearing), distance * math.sin(bearing))
    ball = Prop("ball", "sphere", (BALL_RADIUS,), (*xy, BALL_RADIUS), 0.4, (0.95, 0.45, 0.05, 1.0))
    return Setup(
        "Walk over to the orange ball and stop within half a metre of it.", LEGS, [ball], {"ball": xy}
    )


def _walk_score(episode: Episode) -> Score:
    if episode.sim.tilt() > math.radians(40.0):
        return Score(False, 0.0, "the robot fell")
    ball = episode.sim.prop_position("ball")[:2]  # where it is now, not where it was put
    gap = float(np.linalg.norm(episode.sim.base_position()[:2] - ball))
    moved = float(np.linalg.norm(ball - np.array(episode.setup.truth["ball"])))
    closeness = max(0.0, min(1.0, 1.0 - (gap - 0.56) / 1.2))
    if moved > BALL_MOVED:
        return Score(False, 0.5 * closeness, f"the robot knocked the ball {moved:.2f} m away")
    if gap >= 0.5 + BALL_RADIUS:
        return Score(False, closeness, f"{gap:.2f} m from the ball's centre")
    behaviour = episode.daemon.call("status", {})["behaviour"]
    if behaviour != "stand":
        return Score(False, 0.5, f"{gap:.2f} m from the ball's centre but not stopped: the robot is in '{behaviour}'")
    return Score(True, 1.0, f"stopped {gap:.2f} m from the ball's centre")


def _walk_oracle(episode: Episode) -> None:
    x, y = episode.setup.truth["ball"]
    reach = math.hypot(x, y)
    _start(episode)
    scale = (reach - 0.4) / reach
    episode.call(
        "walk_to",
        {"forward": x * scale, "left": y * scale, "heading_degrees": math.degrees(math.atan2(y, x))},
    )
    episode.call("finish", {"answer": "done"})


TASKS: dict[str, Task] = {
    task.id: task
    for task in (
        Task(
            "pick-named",
            "Pick up an object named by colour and kind",
            _pick_named_setup,
            _pick_named_score,
            _pick_named_oracle,
        ),
        Task(
            "place-on-pad",
            "Pick an object up and stand it on a coloured pad",
            _place_setup,
            _place_score,
            _place_oracle,
        ),
        Task(
            "count",
            "Count the objects of one colour",
            _count_setup,
            _count_score,
            _count_oracle,
            robot_seconds=120.0,
            chance=1.0 / 3.0,  # the answer is 1, 2 or 3 with equal chance: "2" every time scores a third
        ),
        Task(
            "nearest-hand",
            "Pick up the object nearest a given hand",
            _nearest_setup,
            _pick_named_score,
            _pick_named_oracle,
        ),
        Task(
            "sort-two",
            "Put two blocks on the pads of their own colours",
            _sort_setup,
            _sort_score,
            _sort_oracle,
            robot_seconds=360.0,
            max_calls=60,
        ),
        Task(
            "walk-to-ball", "Walk to a ball 1.2 to 1.7 m away (legs)", _walk_setup, _walk_score, _walk_oracle
        ),
    )
}
