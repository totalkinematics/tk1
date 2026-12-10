"""KineBench tasks: a scene drawn from a seed, an instruction, a ground-truth score, and a privileged oracle.

Every task runs on the simulated tk1 through the same MCP tools any model uses on the robot. The oracle reads the
true object positions and solves the task through those tools, which proves it can be done. A task is kept only
if its oracle succeeds and an agent that does nothing fails (tests/test_kinebench.py checks both on every task).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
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


_REACH_LOCK = threading.Lock()
_REACH_CACHE: dict[str, bool] | None = None
_REACH_LOADED_PATH: Path | None = None
_REACH_PATH: Path | None = None
_FLOAT_RE = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_REACH_KEY_RE = re.compile(
    rf"^(?:g:(?:left|right):{_FLOAT_RE}:{_FLOAT_RE}:[a-z0-9_-]+:{_FLOAT_RE}:{_FLOAT_RE}"
    rf"|p:(?:left|right):{_FLOAT_RE}:{_FLOAT_RE}:[a-z0-9_-]+:{_FLOAT_RE}:{_FLOAT_RE}:{_FLOAT_RE}"
    rf"(?::{_FLOAT_RE}:{_FLOAT_RE})?)$"
)


def _canon(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def _reach_cache_dir() -> Path:
    override = os.environ.get("TK1_REACH_CACHE_DIR")
    if override:
        return Path(override)
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "tk1"


@lru_cache(maxsize=1)
def _reach_digest() -> str:
    import skills.kinematics as skills_kinematics
    import skills.robot as skills_robot
    import spec.actuators as spec_actuators
    import spec.kinematics as spec_kinematics
    import spec.robot as spec_robot

    digest = hashlib.sha256()
    for module_file in (
        Path(spec_actuators.__file__ or ""),
        Path(spec_robot.__file__ or ""),
        Path(spec_kinematics.__file__ or ""),
        Path(skills_kinematics.__file__ or ""),
        Path(skills_robot.__file__ or ""),
        Path(__file__).resolve(),
    ):
        digest.update(module_file.read_bytes())
    digest.update(f"{TABLE_TOP}:{DROP}:{STAND.base_height}".encode())
    return digest.hexdigest()[:16]


def _reach_cache_path() -> Path:
    if _REACH_PATH is not None:
        return _REACH_PATH
    return _reach_cache_dir() / f"kinebench-reach-{_reach_digest()}.json"


def _load_reach_cache(path: Path) -> dict[str, bool]:
    try:
        if not path.exists():
            return {}
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    return {
        k: v
        for k, v in loaded.items()
        if isinstance(k, str) and _REACH_KEY_RE.match(k) is not None and isinstance(v, bool)
    }


def _save_reach_cache(path: Path, cache: dict[str, bool]) -> None:
    fd: int | None = None
    tmp_name: str | None = None
    try:
        cache_dir = _reach_cache_dir()
        existed = path.parent.exists()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not existed and path.parent == cache_dir:
            os.chmod(path.parent, 0o700)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        os.fchmod(fd, 0o600)
        fh = os.fdopen(fd, "w", encoding="utf-8")
        fd = None
        with fh:
            json.dump(cache, fh, allow_nan=False)
        os.replace(tmp_name, path)
        tmp_name = None
    except OSError:
        pass
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _reset_reach_cache(path: Path | None = None) -> None:
    """Clear in-memory reach caches and optionally point the disk cache at `path` (for test isolation)."""
    global _REACH_CACHE, _REACH_LOADED_PATH, _REACH_PATH
    with _REACH_LOCK:
        _REACH_CACHE = None
        _REACH_LOADED_PATH = None
        _REACH_PATH = path
        _reach_digest.cache_clear()
        _table_held_up.cache_clear()


def _reach_lookup(key: str, compute: Callable[[], bool]) -> bool:
    global _REACH_CACHE, _REACH_LOADED_PATH
    with _REACH_LOCK:
        path = _reach_cache_path()
        if _REACH_CACHE is None or _REACH_LOADED_PATH != path:
            _REACH_CACHE = _load_reach_cache(path)
            _REACH_LOADED_PATH = path
        if key in _REACH_CACHE:
            return _REACH_CACHE[key]
    value = bool(compute())
    with _REACH_LOCK:
        path = _reach_cache_path()
        if _REACH_CACHE is None or _REACH_LOADED_PATH != path:
            _REACH_CACHE = _load_reach_cache(path)
            _REACH_LOADED_PATH = path
        _REACH_CACHE[key] = value
        _save_reach_cache(path, _REACH_CACHE)
    return value


def _graspable(x: float, y: float, kind: Kind) -> bool:
    side = "left" if y >= 0.0 else "right"
    x_val, y_val = _canon(x), _canon(y)
    half_h, width = _canon(kind.half_height), _canon(kind.width)
    key = f"g:{side}:{x_val!r}:{y_val!r}:{kind.name}:{half_h!r}:{width!r}"

    def compute() -> bool:
        target = np.array([x_val, y_val, TABLE_TOP + half_h - STAND.base_height])
        return grasp_plan(side, target, width, _hanging(side)) is not None  # type: ignore[arg-type]

    return _reach_lookup(key, compute)


@lru_cache(maxsize=4096)
def _table_held_up(
    side: str, kind: Kind, xy: tuple[float, float] | None = None
) -> tuple[float, float, float] | None:
    sign = 1.0 if side == "left" else -1.0
    gx, gy = (0.25, 0.13 * sign) if xy is None else xy
    target = np.array([gx, gy, TABLE_TOP + kind.half_height - STAND.base_height])
    gp = grasp_plan(side, target, kind.width, _hanging(side))  # type: ignore[arg-type]
    if gp is None or len(gp) < 3:
        return None
    u = kinematics._arm_poses(side, gp[2])[1][:3, :3].T @ np.array([0.0, 0.0, 1.0])  # type: ignore[arg-type]
    return (float(u[0]), float(u[1]), float(u[2]))


def _placeable(
    x: float, y: float, kind: Kind, top: float, item_xy: tuple[float, float] | None = None
) -> bool:
    side = "left" if y >= 0.0 else "right"
    x_val, y_val, top_val = _canon(x), _canon(y), _canon(top)
    half_h, width = _canon(kind.half_height), _canon(kind.width)
    if item_xy is None:
        key = f"p:{side}:{x_val!r}:{y_val!r}:{kind.name}:{half_h!r}:{width!r}:{top_val!r}"
        canon_item: tuple[float, float] | None = None
    else:
        ix_val, iy_val = _canon(item_xy[0]), _canon(item_xy[1])
        key = f"p:{side}:{x_val!r}:{y_val!r}:{kind.name}:{half_h!r}:{width!r}:{top_val!r}:{ix_val!r}:{iy_val!r}"
        canon_item = (ix_val, iy_val)

    def compute() -> bool:
        target = np.array([x_val, y_val, top_val + half_h + DROP - STAND.base_height])
        u = _table_held_up(side, kind, canon_item)
        held_up = None if u is None else np.array(u, dtype=float)
        max_h = max(0.08, 2.0 * (TABLE_TOP + half_h - 0.50))
        return (
            place_plan(side, target, width, _hanging(side), held_up=held_up, max_height=max_h) is not None  # type: ignore[arg-type]
        )

    return _reach_lookup(key, compute)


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


def _rest(item: Item) -> np.ndarray:
    return np.array([*item.xy, TABLE_TOP + item.kind.half_height])


def _finite_state(episode: Episode, items: Sequence[Item] = ()) -> bool:
    """True only when simulation has not diverged and clock, physics state, base pose, and named props are finite."""
    sim = episode.sim
    if getattr(sim, "diverged", False):
        return False
    data = sim.data
    if not (
        math.isfinite(float(sim.now()))
        and math.isfinite(float(sim.tilt()))
        and math.isfinite(float(sim.base_height()))
        and np.isfinite(sim.base_position()).all()
        and np.isfinite(data.body(BASE).xmat).all()
        and np.isfinite(data.qpos).all()
        and np.isfinite(data.qvel).all()
        and np.isfinite(data.xpos).all()
        and np.isfinite(data.xmat).all()
    ):
        return False
    for item in items:
        if not (
            np.isfinite(sim.prop_position(item.name)).all()
            and np.isfinite(data.body(item.name).xmat).all()
            and np.isfinite(data.joint(item.name).qvel).all()
        ):
            return False
    return True


def _lifted(episode: Episode, item: Item) -> bool:
    pos = episode.sim.prop_position(item.name)
    return bool(np.isfinite(pos).all() and pos[2] > TABLE_TOP + item.kind.half_height + 0.03)


def _upright(episode: Episode, name: str) -> bool:
    body = episode.sim.data.body(name)
    xmat = body.xmat
    return bool(
        np.isfinite(body.xpos).all()
        and np.isfinite(xmat).all()
        and float(xmat[8]) > math.cos(math.radians(15.0))
    )


SETTLE = 1.0
"""Robot seconds a pick or place scene runs on before it is scored, the robot holding whatever it is doing, so an object
in flight or still sliding comes to rest first: the scorers judged the instant `finish` was called (Neon review
2026-12-02, M13). Short, as a held object creeps out of the simulated jaws after 11 to 15 s."""
STILL = 0.02
"""m/s. A placed object moving faster than this is not standing on its pad."""
STAND_MIN_HEIGHT = 0.28
"""m. Minimum legged base height considered upright, matching WalkEnv's fall check (sim/train/env.py)."""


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
    qvel = episode.sim.data.joint(item.name).qvel
    if not (np.isfinite(centre).all() and np.isfinite(qvel).all()):
        return False
    inside = all(abs(centre[i] - pad.xy[i]) < pad.half for i in (0, 1))
    resting = abs(centre[2] - (pad.top + item.kind.half_height)) < 0.01
    speed = float(np.linalg.norm(qvel[:3]))
    still = math.isfinite(speed) and speed < STILL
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
        pos = episode.sim.prop_position(item.name)
        moved = float(np.linalg.norm(pos - _rest(item)))
        if (
            not (np.isfinite(pos).all() and math.isfinite(moved))
            or moved > 0.05
            or not _upright(episode, item.name)
        ):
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


def _pick_named_score_settled(episode: Episode) -> Score:
    """Score a pick-named episode on its already-settled state."""
    items, target = episode.setup.truth["items"], episode.setup.truth["target"]
    if not _finite_state(episode, items):
        return Score(False, 0.0, "non-finite simulation state")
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


def _pick_named_score(episode: Episode) -> Score:
    """Held means up, touched by the robot and by nothing else, with the robot running: a target set down on another
    object scored 'holding' with both hands empty (Neon review 2026-12-02, M13)."""
    episode.settle(SETTLE)
    return _pick_named_score_settled(episode)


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
    if not _finite_state(episode, [item]):
        return Score(False, 0.0, "non-finite simulation state")
    in_hand = _touching(episode, item)[0]
    if _on_pad(episode, item, pad):
        if in_hand:
            return Score(False, 0.5, f"the {item.label} is on the pad but still in the hand")
        safety = episode.daemon.call("status", {})["safety"]
        if safety != "running":
            return Score(False, 0.5, f"the {item.label} stands on the pad but the robot has stopped (safety: {safety})")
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
    if hasattr(episode, "sim") and not _finite_state(episode, episode.setup.truth.get("items", ())):
        return Score(False, 0.0, "non-finite simulation state")
    wanted = episode.setup.truth["answer"]
    numbers = re.findall(r"[-\u2212]?(?:\d+(?:\.\d+)?|\.\d+)", episode.answer or "")
    if len(numbers) == 1:
        token = numbers[0]
        sign = -1 if token[0] in ("-", "\u2212") else 1
        body = token[1:] if sign < 0 else token
        whole, _, frac = body.partition(".")
        if whole and len(whole) <= 6 and len(frac) <= 6 and (not frac or set(frac) <= {"0"}):
            if sign * int(whole) == wanted:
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
    items = episode.setup.truth["items"]
    if not _finite_state(episode, items):
        return Score(False, 0.0, "non-finite simulation state")
    pairs = list(zip(items, episode.setup.truth["pads"], strict=True))
    done = [item.label for item, pad in pairs if _placed(episode, item, pad)]
    if len(done) == len(pairs):
        safety = episode.daemon.call("status", {})["safety"]
        if safety != "running":
            return Score(
                False,
                0.5,
                f"on their pads: {', '.join(done)}, but the robot has stopped (safety: {safety})",
            )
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
    episode.settle(SETTLE)
    if not _finite_state(episode):
        return Score(False, 0.0, "non-finite simulation state")
    base_pos = episode.sim.base_position()
    base_height = float(episode.sim.base_height())
    tilt = float(episode.sim.tilt())
    if not (
        math.isfinite(tilt)
        and tilt <= math.radians(40.0)
        and math.isfinite(base_height)
        and base_height >= STAND_MIN_HEIGHT
        and float(base_pos[2]) >= STAND_MIN_HEIGHT
    ):
        return Score(False, 0.0, "the robot fell")
    ball_pos = episode.sim.prop_position("ball")  # where it is now, not where it was put
    ball_xmat = episode.sim.data.body("ball").xmat
    ball_qvel = episode.sim.data.joint("ball").qvel
    if not (
        np.isfinite(ball_pos).all()
        and np.isfinite(ball_xmat).all()
        and np.isfinite(ball_qvel).all()
    ):
        return Score(False, 0.0, "non-finite simulation state")
    ball = ball_pos[:2]
    gap = float(np.linalg.norm(base_pos[:2] - ball))
    moved = float(np.linalg.norm(ball - np.array(episode.setup.truth["ball"])))
    if not (math.isfinite(gap) and math.isfinite(moved)):
        return Score(False, 0.0, "non-finite simulation state")
    closeness = max(0.0, min(1.0, 1.0 - (gap - 0.56) / 1.2))
    if moved > BALL_MOVED:
        return Score(False, 0.5 * closeness, f"the robot knocked the ball {moved:.2f} m away")
    if gap >= 0.5 + BALL_RADIUS:
        return Score(False, closeness, f"{gap:.2f} m from the ball's centre")
    status = episode.daemon.call("status", {})
    behaviour = status["behaviour"]
    if behaviour != "stand":
        return Score(False, 0.5, f"{gap:.2f} m from the ball's centre but not stopped: the robot is in '{behaviour}'")
    if status["safety"] != "running":
        return Score(
            False,
            0.5,
            f"{gap:.2f} m from the ball's centre but the robot has stopped (safety: {status['safety']})",
        )
    root_speed = float(np.linalg.norm(episode.sim.data.joint("root").qvel[:3]))
    if not math.isfinite(root_speed) or root_speed >= STILL:
        return Score(False, 0.5, f"{gap:.2f} m from the ball's centre but still moving ({root_speed:.2f} m/s)")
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


# --- walk to a table and pick an object (legs) -----------------------------------------------------------


def _walk_and_pick_setup(rng: np.random.Generator) -> Setup:
    distance = float(rng.uniform(0.6, 1.0))
    table = Prop(
        "table",
        "box",
        (0.2, 0.35, TABLE_TOP / 2),
        (distance + 0.36, 0.0, TABLE_TOP / 2),
        20.0,
        TABLE.rgba,
        fixed=True,
    )
    colours = [str(c) for c in rng.choice(list(COLOURS), size=2, replace=False)]
    side = _side(rng)
    target = Item("item0", colours[0], BLOCK, (distance + 0.21, side * 0.15))
    other = Item("item1", colours[1], BLOCK, (distance + 0.24, -side * 0.15))
    items = [target, other]
    return Setup(
        f"Walk up to the table, pick up the {target.label} and hold it.",
        LEGS,
        [table, *(i.prop() for i in items)],
        {"distance": distance, "items": items, "target": target},
    )


def _walk_and_pick_score(episode: Episode) -> Score:
    """Walk-and-pick runs on legs: hold the target undisturbed while upright and standing still."""
    episode.settle(SETTLE)
    if not _finite_state(episode, episode.setup.truth["items"]):
        return Score(False, 0.0, "non-finite simulation state")
    base_pos = episode.sim.base_position()
    base_height = float(episode.sim.base_height())
    tilt = float(episode.sim.tilt())
    if not (
        math.isfinite(tilt)
        and tilt <= math.radians(40.0)
        and math.isfinite(base_height)
        and base_height >= STAND_MIN_HEIGHT
        and float(base_pos[2]) >= STAND_MIN_HEIGHT
    ):
        return Score(False, 0.0, "the robot fell")
    result = _pick_named_score_settled(episode)
    if not result.success:
        return result
    behaviour = episode.daemon.call("status", {})["behaviour"]
    if behaviour != "stand":
        target = episode.setup.truth["target"]
        return Score(False, 0.5, f"holding the {target.label} but not standing: the robot is in '{behaviour}'")
    root_speed = float(np.linalg.norm(episode.sim.data.joint("root").qvel[:3]))
    if not math.isfinite(root_speed) or root_speed >= STILL:
        target = episode.setup.truth["target"]
        return Score(False, 0.5, f"holding the {target.label} but still moving ({root_speed:.2f} m/s)")
    return result


def _walk_and_pick_oracle(episode: Episode) -> None:
    target = episode.setup.truth["target"]
    distance = episode.setup.truth["distance"]
    _start(episode)
    episode.call("walk_to", {"forward": distance - 0.02, "left": 0.0, "heading_degrees": 0.0})
    base = episode.sim.base_position()
    rot = episode.sim.data.body(BASE).xmat.reshape(3, 3)
    rel = rot.T @ (episode.sim.prop_position(target.name) - base)
    episode.call(
        "pick",
        {"x": float(rel[0]), "y": float(rel[1]), "z": float(rel[2]), "width": target.kind.width},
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
        Task(
            "walk-and-pick",
            "Walk up to a table and pick up a named block (legs)",
            _walk_and_pick_setup,
            _walk_and_pick_score,
            _walk_and_pick_oracle,
        ),
    )
}
