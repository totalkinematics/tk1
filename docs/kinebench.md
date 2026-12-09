# KineBench

KineBench measures how well general-purpose frontier models, such as Claude, Gemini and GPT, generalize to operating
a robot body. None of them is trained to drive a robot, so the question is how far their general abilities carry
over to a body.

The mechanism is perception and tool calls, not conversation. A model gets a task instruction and the tk1's MCP
tools. It perceives through tool replies: `look` returns a photo, `locate` turns a pixel of the depth camera into
metres in the robot's frame, `get_status` reports the robot's state. It acts through structured tool calls:
`point_head`, `walk_to`, `turn`, `pick`, `place`. Google's
[Gemini Robotics-ER](https://ai.google.dev/gemini-api/docs/robotics-overview) works the same way: it reasons
spatially over camera images and acts by calling the robot's functions. KineBench scores what happens in the world,
from MuJoCo's ground truth: is the bottle standing on the pad, is the robot holding the red block, did it stop next
to the ball.

It also has a practical use: telling us which model should drive the tk1, at what effort and at what cost per task.

## What a model sees

A model here gets exactly what it would get driving the real robot, the depth photo's view included: the simulated
camera renders the D435i colour stream's 42.5 degree vertical field (at C7a the unit's own intrinsics replace it). That is the MCP server in
`mcp_server/server.py`: its tool names, descriptions and argument schemas, and its replies, photos included.
KineBench adds a single `finish` tool, and a short preface to the server's instructions saying the episode is
simulated. The robot and its surroundings are simulated in MuJoCo, behind the same daemon, safety supervisor and
skills that run on the robot. A model that does well here has learned to use the real interface, not a benchmark
API.

| Tool | Does |
|---|---|
| `get_status` | What the robot is doing, faults, tilt, which lower module it has |
| `stand` | Stand up, or recover after a stop |
| `point_head` | Pan and tilt the head |
| `look` | A photo from a head or wrist camera, or `rear`, the phone's view behind the robot |
| `locate` | A pixel of the depth photo to a position in metres |
| `walk_to`, `turn` | Move, on legs or wheels |
| `pick`, `place`, `release` | Grasp an object at a position, set it down at another, or open a gripper to release what it holds |
| `show_face` | An expression and a caption on the face, the phone on top of the head |
| `stop` | Go limp |
| `finish` | End the episode, with an answer if one was asked for |

The robot's clock runs while the model thinks. Each response's latency is added to the robot's time, so a model
that takes a minute per step is a minute slower in the world, as it would be on the real robot. Every episode
has a limit on robot time and on tool calls.

## Tasks

| Task | Body | What it tests |
|---|---|---|
| `pick-named` | stand | Find an object by colour and kind among others, locate it, grasp it without knocking the rest |
| `place-on-pad` | stand | Pick and place: stand an object on a coloured pad |
| `count` | stand | Look, and count the objects of one colour |
| `nearest-hand` | stand | Spatial reasoning about the robot's own body: pick the object nearest a given hand |
| `sort-two` | stand | A two-step plan with both hands: each block to the pad of its colour |
| `walk-to-ball` | legs | Find a target, judge its distance, walk there and stop: scored against where the ball ends up after 1 s of settling, failed if the robot knocked it more than 5 cm, and the robot must be standing still and running. Since 2026-12-02 `walk_to` stops 0.4 m short of the ball by itself, so a model that aims at the ball itself succeeds too, where before it knocked the ball away: `walk-to-ball` numbers from before then are not comparable |
| `walk-and-pick` | legs | Walk up to a table 0.6 to 1.0 m ahead, pick up the named block without disturbing the distractor, and hold it while standing |

Each episode draws its scene from a seed: object colours, shapes, positions and distractors. Scores come from
the simulation's ground truth, never from the model's own report. A pick, place or walk task's scene runs on for 1 s of
robot time after `finish`, the robot holding what it is doing, before it is scored. An object is held when it is
3 cm above where it rested, the robot touches it and nothing else does (the table, a pad, another object), and the
robot is still running; it is placed when it stands upright on its pad, at rest, nothing of the robot touches it, and
the robot is still running.

## Why the scores mean something

Every task must pass two checks, and `tests/test_kinebench.py` enforces both:

1. **It can be done.** Each task has an oracle that reads the true positions and solves it through the same
   tools. If the oracle fails, the task is broken, not the model.
2. **It isn't free.** An agent that does nothing must fail. Otherwise the task measures the scene, not the model.

Target objects are placed only where the arm's planner can reach them, so a failure is the model's, not the
robot's.

The floor is not always zero. `count`'s answer is 1, 2 or 3 with equal chance, so an agent that answers "2" without
looking scores 33%. The summary table prints each task's chance rate in its first row; read a model's score against
that row, not against the null agent's 0%.

A failure of the harness is not a miss by the model. An episode that ends on an API error (a rate limit, a timeout,
a dropped connection, a bad key), on a response cut off at the token limit, or on a MuJoCo physics divergence is
recorded with `error` set, left out of every success rate, and counted in the table's `Errored` column; `run` and
`report` then exit with status 1. Run such episodes again before comparing models: two models compared on different
days must not be compared on their APIs' uptime.

## Running it

```sh
uv run python -m kinebench list
uv run python -m kinebench validate                     # oracle passes and null fails, on every task
uv run python -m kinebench run --agent oracle --seeds 3
uv run --extra bench python -m kinebench run --agent claude:claude-opus-5-5@high --seeds 5
uv run --extra bench python -m kinebench run --agent gemini:<model> --seeds 5
uv run python -m kinebench report logs/kinebench/*/episodes.jsonl
```

| Agent | Needs |
|---|---|
| `null`, `oracle` | Nothing. The floor and the ceiling: does nothing, and solves each task from the true positions |
| `seer` | Nothing. A scripted baseline that knows only the instruction: tilts the head, finds the object by colour, `locate`s it and picks. 3 of 6 `pick-named` scenes, which shows the tools are enough for a model that sees as well |
| `claude:<model>[@effort]` | `ANTHROPIC_API_KEY`, or an `ant auth login` profile. Adaptive thinking, asked for by name, at the effort given (default `high`), streamed with a 64,000-token limit. A model that takes neither adaptive thinking nor `effort` fails its request and is recorded as errored, not scored |
| `openai:<model>` | `OPENAI_API_KEY` |
| `gemini:<model>` | `GEMINI_API_KEY`, through Google's OpenAI-compatible endpoint |

Each run writes `logs/kinebench/<time>-<agent>[-<n>]/episodes.jsonl` (and keeps its MCP call log in `mcp_calls.jsonl`
beside it instead of writing to `logs/mcp_calls.jsonl`): `<agent>` has `/` and `:` replaced by `_`, and a `-<n>` suffix
(`-2`, `-3`, …) is added only when that folder already exists (for instance when two runs start in the same second).
`report` groups rows by each record's `agent` field rather than the folder name, so the
`logs/kinebench/*/episodes.jsonl` glob aggregates suffixed runs cleanly. Each line records the instruction, the score and why,
every tool call with its reply, robot time, thinking time, tokens and safety events, plus `error` (why the harness
ended it, or null), `stop` (why it ended: `finish`, `end_turn` when the model stopped calling tools, `refusal`,
`time`, `calls` or `error`) and `settings` (the thinking mode and effort the model was asked for). The run also
writes a `summary.md` table: wins over scored episodes per task, the overall rate, the errored count, the stops and
the settings, under a first row of chance rates.

**Numbers from before 2026-11-21 are not comparable.** Until then an API error and a response cut off at 16,000
tokens were scored as misses, Claude models were sent no thinking setting (so Opus 5.x thought and 4.x models did
not, under one label), and `walk-to-ball` was scored against where the ball started, with no check that the robot
had stopped or had not kicked it. Run a model again before putting it in a table beside a newer run.

**Grip tasks from before 2026-12-03 are not comparable.** On 2026-12-02 the evaluation model gained MuJoCo's noslip
pass, which keeps a squeezed object from creeping out of the jaws, and that changed every grip result after a model's
thinking time, not only where the empty-hand rule misfired. On 2026-12-03 the scorers began letting the scene settle
and judging holding and letting go from contacts: before, a target set down on another object scored as held with both
hands empty, and an item lowered onto its pad and never let go scored as placed. Across that scoring change the oracle
and null agents scored the same on seeds 0 to 19 of the four grip tasks, and `seer` on seeds 0 to 7 of `pick-named`.

Model runs call paid APIs. A full run is 7 tasks × 5 seeds, about 35 episodes of up to 40 tool calls each (60 on `sort-two`).

Claude runs have no refusal fallback. A fallback model finishing the episode would credit one model with another's
work, so a refusal ends the episode and is recorded as one.

## What is verified and what is not

| | Status |
|---|---|
| Every task solvable by the oracle and failed by a null agent | Tested, `tests/test_kinebench.py` |
| The Claude and OpenAI-compatible adapters drive an episode end to end, photos included | Tested against scripted stand-in clients |
| The adapters against the live APIs | Not yet run: it needs keys and a go-ahead to spend |
| Simulated grasping | Contact physics with the SO-101's real jaw faces, `tests/test_grasp.py`. An upper bound until C7: the jaws' friction (1.5) and the 25% thermal overload fallback are not measured, though the simulated squeeze now matches the configured 50% limit (1.5 N·m, `GRIPPER_MAX_TORQUE`), and a real grip may still slip sooner |

## Next

- **A control track for robotics models.** Models such as vision-language-action policies act on joints or
  end-effector targets at 10 to 50 Hz, not through tool calls. They need a second interface: camera frames and
  joint state in, arm and gripper targets out, scored on the same tasks.
- **Wheels and more legs.** Tasks for the wheeled base, and multi-step carry-and-place tasks on legs.
- **Harder perception.** Clutter, similar distractors, objects partly hidden, changing lighting.
- **A real-robot track.** The same tasks on a physical tk1 with a fixed table layout, scored by a person against
  the same rules. This is where the simulation gap becomes visible.
- **A public leaderboard** once the task set is stable.
