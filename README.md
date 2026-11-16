<img src="assets/icon.svg" width="64" height="64" alt="">

# Humanoid v1

A 1.04 m, 19.5 kg walking humanoid that Claude directs in plain language. It runs on 22 RobStride
actuators, with two SO-101 grippers, a RealSense depth camera and a colour stereo pair. The design is
complete and verified in simulation. To build it, buy the parts, have the custom parts made from the
files in `cad/out`, and follow `docs/build.md`.

![Humanoid v1](docs/img/robot.png)

| Read | For |
|---|---|
| [docs/plan.md](docs/plan.md) | What the robot is, how each choice was checked, what changed from the first plan |
| [docs/bom.md](docs/bom.md) | Every item to buy, with price, link and date, in three orders |
| [docs/build.md](docs/build.md) | Making the parts, assembly, wiring, commissioning, gates |
| [docs/harness.md](docs/harness.md) | Cable cut list |
| [docs/software.md](docs/software.md) | Setting up the robot's computer, simulation, training, connecting Claude |

## Quick start

```sh
uv sync --extra cad --extra train
uv run python -m tools.fetch_vendor        # vendor models, pinned by SHA-256
uv run python -m cad.export --files        # STEP, DXF, drawings, part lists
uv run python -m cad.check                 # clash sweep and hole probes
uv run python -m tools.walk_eval           # the walking policy through the real control stack
uv run pytest                              # everything
```

Run the robot in simulation and drive it as Claude would:

```sh
uv run python -m lowlevel.daemon --sim
HUMANOID_SIM=1 uv run python -m mcp_server.server
```

## Layout

| Folder | Holds |
|---|---|
| `spec/` | The robot: joints, actuators, dimensions, CAN map, mass budget. Everything else reads it |
| `cad/` | CadQuery part scripts, assembly, design checks, manufacturing export |
| `sim/` | MuJoCo model built from the spec and CAD, simulated actuators, policy training |
| `lowlevel/` | CAN and power-board drivers, IMU and servo links, safety supervisor, control loop, daemon, IMU firmware |
| `sysid/` | Bench tools: actuator setup, step and sweep tests, model fit |
| `skills/`, `mcp_server/` | What Claude can ask for, and the MCP tools that expose it |
| `tools/` | Gates and generators: torque check, walk evaluation, BOM, wiring, harness, renders |
| `bom/` | Purchase data behind `docs/bom.md` |
| `config/` | The robot computer's settings, udev rules, CAN network, service file |
| `tests/` | About 100 checks |

Vendor models are not redistributed. `tools.fetch_vendor` downloads them from RobStride's and The Robot
Studio's public repositories.
