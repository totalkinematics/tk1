# KineBench

KineBench measures how well general-purpose frontier models, such as Claude, Gemini and GPT, generalize to operating
a robot body. None of them is trained to drive a robot, so the question is how far their general abilities carry
over to a body.

The mechanism is perception and tool calls, not conversation. A model gets a task instruction and the TK1's MCP
tools. It perceives through tool replies: `look` returns a photo, `locate` turns a pixel of the depth camera into
metres in the robot's frame, `get_status` reports the robot's state. It acts through structured tool calls:
`point_head`, `walk_to`, `turn`, `pick`, `place`. Google's
[Gemini Robotics-ER](https://ai.google.dev/gemini-api/docs/robotics-overview) works the same way: it reasons
spatially over camera images and acts by calling the robot's functions. KineBench scores what happens in the world,
from MuJoCo's ground truth: is the bottle standing on the pad, is the robot holding the red block, did it stop next
to the ball.

It also has a practical use: telling us which model should drive the TK1, at what effort and at what cost per task.

## What a model sees

A model here gets exactly what it would get driving the real robot. That is the MCP server in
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
| `pick`, `place` | Grasp an object at a position, set it down at another |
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
| `walk-to-ball` | legs | Find a target, judge its distance and walk there |

Each episode draws its scene from a seed: object colours, shapes, positions and distractors. Scores come from
the simulation's ground truth, never from the model's own report.

## Why the scores mean something

Every task must pass two checks, and `tests/test_kinebench.py` enforces both:

1. **It can be done.** Each task has an oracle that reads the true positions and solves it through the same
   tools. If the oracle fails, the task is broken, not the model.
2. **It isn't free.** An agent that does nothing must fail. Otherwise the task measures the scene, not the model.

Target objects are placed only where the arm's planner can reach them, so a failure is the model's, not the
robot's.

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
| `claude:<model>[@effort]` | `ANTHROPIC_API_KEY`, or an `ant auth login` profile. Adaptive thinking at the effort given |
| `openai:<model>` | `OPENAI_API_KEY` |
| `gemini:<model>` | `GEMINI_API_KEY`, through Google's OpenAI-compatible endpoint |

Each run writes `logs/kinebench/<time>-<agent>/episodes.jsonl`. Each line records the instruction, the score and why,
every tool call with its reply, robot time, thinking time, tokens and safety events. The run also writes a
`summary.md` table.

Model runs call paid APIs. A full run is 6 tasks × 5 seeds, about 30 episodes of 5 to 40 tool calls each.

Claude runs have no refusal fallback. A fallback model finishing the episode would credit one model with another's
work, so a refusal ends the episode and is recorded as one.

## What is verified and what is not

| | Status |
|---|---|
| Every task solvable by the oracle and failed by a null agent | Tested, `tests/test_kinebench.py` |
| The Claude and OpenAI-compatible adapters drive an episode end to end, photos included | Tested against scripted stand-in clients |
| The adapters against the live APIs | Not yet run: it needs keys and a go-ahead to spend |
| Simulated grasping | Contact physics with the SO-101's real jaw faces, `tests/test_grasp.py` |

## Next

- **A control track for robotics models.** Models such as vision-language-action policies act on joints or
  end-effector targets at 10 to 50 Hz, not through tool calls. They need a second interface: camera frames and
  joint state in, arm and gripper targets out, scored on the same tasks.
- **Wheels and more legs.** Tasks for the wheeled base, and walking tasks that end in a grasp.
- **Harder perception.** Clutter, similar distractors, objects partly hidden, changing lighting.
- **A real-robot track.** The same tasks on a physical TK1 with a fixed table layout, scored by a person against
  the same rules. This is where the simulation gap becomes visible.
- **A public leaderboard** once the task set is stable.
