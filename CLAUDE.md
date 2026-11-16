# TK1 by Total Kinematics

The TK1 (totalkinematics.tech): a 1.04 m, 19.5 kg walking humanoid on 22 RobStride actuators, with SO-101 two-finger grippers, a RealSense
depth camera and a colour stereo pair. Claude directs it at a high level (walk to things, pick them up)
through an MCP server.

Plan and reasoning: `docs/plan.md`. Orders, manufacturing, assembly, wiring and commissioning: `docs/build.md`.
Software setup: `docs/software.md`. Read the first two before changing anything structural.

## Locked decisions
- Structure: plate yokes, no tubes. Machined 6061 brackets and adapters (JLCCNC), laser-cut 6061 plates and
  bent 5052 sheet (SendCutSend), MJF PA12 head. Every actuator housing bolts to aluminum.
- Actuators: RS03 at hip roll, hip pitch and knee; RS06 ankle pitch; RS00 ankle roll and elbow; RS02 hip yaw,
  shoulder pitch and roll; EL05 arm yaw and wrist roll. 48 V nominal (12S LiPo), four CAN buses plus one for
  the power board. Joint codes LL1-6, RL1-6, LA1-5, RA1-5; CAN IDs 11-16, 21-26, 31-35, 41-45.
- Power: RobStride power board does pre-charge, regen clamp, branch e-stop and telemetry. No bleeder module,
  no anti-spark switch. XT90-S key is the main switch.
- Computer: Intel N100 mini PC, Ubuntu 24.04. The old Jetson Nano is not used.
- Training: own PPO on CPU against MuJoCo (`sim/train`). Isaac Lab is not required.

## Repo layout
`spec/` the one description of the robot. `cad/` CadQuery parts, assembly, checks, export. `sim/` MuJoCo model,
simulated actuators, training. `lowlevel/` driver, safety supervisor, control loop, daemon. `sysid/` bench
tools. `skills/` and `mcp_server/` what Claude calls. `tools/` gates and generators. `tests/` everything.

## Rules
- The spec is the source of truth. CAD, simulation, driver, BOM, wiring and harness all read `spec/`. Change a
  number there, then rerun `cad.export --files`, `cad.check`, `tools.bom`, `tools.harness` and `pytest`.
- CAD: CadQuery, millimetres. Design around the vendor STEP models (`tools/fetch_vendor`), never guessed
  dimensions. Actuator bolt circles are tested against those models. Mirror left and right from one script.
- Screw and dowel lengths are computed (`cad/lib/build.py`). Never hard-code one.
- Safety limits live only in `lowlevel/safety.py`. Only `SafeRobot` may send actuator commands.
- Log every part's weighed mass in `tools/mass_table.csv`.

## Current phase
Design complete and verified in simulation. Next: order 1 (bench kit), then commissioning steps C1 to C4.
