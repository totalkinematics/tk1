<img src="assets/brand/total-kinematics-horizontal.svg" width="420" alt="Total Kinematics">

# tk1

The tk1 is Total Kinematics' first humanoid ([totalkinematics.tech](https://totalkinematics.tech)): 1.12 m tall,
built in modules. The top half (torso, arms, head, power, computer) bolts at the waist onto a stand, a wheeled base
or legs, and is built first. Two SO-101 grippers, a RealSense depth camera, a colour stereo pair, and optionally an
iPhone on its head as its face, with its rear cameras watching behind. Any model can drive it: the model sees through
the robot's cameras and depth, and acts by calling the robot's tools over MCP. KineBench measures how well
general-purpose frontier models (Claude, Gemini, GPT) generalize to operating a robot body this way. The design is
complete and verified in simulation. To build one, buy the parts, have the custom parts made from the files in
`cad/out`, and follow `docs/build.md`.

![tk1](docs/img/robot.png)

| Read | For |
|---|---|
| [docs/plan.md](docs/plan.md) | What the robot is, how each choice was checked, what changed from the first plan |
| [docs/bom.md](docs/bom.md) | Every item to buy, with price, link and date, in four orders (three planned, one optional) |
| [docs/build.md](docs/build.md) | Making the parts, assembly, wiring, commissioning, gates |
| [docs/harness.md](docs/harness.md) | Cable cut list |
| [docs/fixtures.md](docs/fixtures.md) | The workshop hoist: a rolling 2x4 frame that holds the robot up while it is built and catches it while it walks |
| [docs/software.md](docs/software.md) | Setting up the robot's computer, simulation, training, connecting a model, the phone app |
| [docs/kinebench.md](docs/kinebench.md) | KineBench: how well general-purpose frontier models generalize to operating a robot body, scored on what happens in the world |

## Quick start

```sh
uv sync --extra cad --extra train
uv run python -m tools.fetch_vendor        # vendor models, pinned by SHA-256
uv run python -m cad.export --files        # STEP, DXF, drawings, part lists
uv run python -m cad.check                 # clash sweep and hole probes
uv run python -m tools.renders             # build-guide renders (docs/img/*.png)
uv run python -m tools.walk_eval           # the walking policy through the real control stack
TK1_REQUIRE_CAD=1 uv run pytest            # everything
```

Run the robot in simulation and drive it as a model would, through its MCP tools:

```sh
uv run python -m lowlevel.daemon --sim --body stand
TK1_SIM=1 uv run python -m mcp_server.server
```

## Layout

| Folder | Holds |
|---|---|
| `spec/` | The robot: joints, actuators, dimensions, CAN map, mass budget. Everything else reads it |
| `cad/` | CadQuery part scripts, assembly, design checks, manufacturing export |
| `sim/` | MuJoCo model built from the spec and CAD, simulated actuators, policy training |
| `lowlevel/` | CAN and power-board drivers, IMU and servo links, safety supervisor, control loop, daemon, IMU firmware |
| `sysid/` | Bench tools: actuator setup, step and sweep tests, model fit |
| `skills/`, `mcp_server/` | What a model can ask the robot to do, and the MCP tools that expose it |
| `kinebench/` | KineBench: tasks, episodes, the model adapters, the runner |
| `ios/` | The iPhone app: the robot's face and extra senses |
| `tools/` | Gates and generators: torque check, walk evaluation, BOM, wiring, harness, renders |
| `bom/` | Purchase data behind `docs/bom.md` |
| `config/` | The robot computer's settings, udev rules, CAN network, service files |
| `tests/` | Over 1,500 checks across 140+ test files |
| `assets/brand/` | The Total Kinematics mark and lockups. `tools/brand.py` draws them from the founder's sketch |

Vendor models are not redistributed. `tools.fetch_vendor` downloads them from RobStride's and The Robot
Studio's public repositories.
