# tk1 by Total Kinematics

The tk1 (totalkinematics.tech): a 1.12 m humanoid built in modules (1.04 m without the phone on its head). A top module (torso, arms, head, power,
computer) bolts at the waist onto a lower module: a stand, a wheeled base, or legs. SO-101 two-finger grippers, a
RealSense depth camera, a colour stereo pair, and optionally an iPhone 16 Pro on top of its head: the face, with rear cameras looking backward. Any
model can drive it: the model sees through the robot's cameras and depth and acts by calling the robot's tools over an MCP
server. KineBench (`kinebench/`) measures how well general-purpose frontier models generalize to doing that.

Plan and reasoning: `docs/plan.md`. Orders, manufacturing, assembly, wiring and commissioning: `docs/build.md`.
Software setup: `docs/software.md`. Read the first two before changing anything structural.

## Locked decisions
- Structure: plate yokes, no tubes. Machined 6061 brackets and adapters (JLCCNC), laser-cut 6061 plates
  (SendCutSend, and Xometry for 0.160 in 6061-T6) and bent 5052 sheet (SendCutSend), MJF PA12 head. Every actuator
  housing bolts to aluminum.
- Actuators: RS03 at hip roll, hip pitch and knee; RS06 ankle pitch; RS00 ankle roll and elbow; RS02 hip yaw,
  shoulder pitch and roll; EL05 arm yaw and wrist roll. 44.4 V nominal, 50.4 V full (12S LiPo; 48 V bench supply), four CAN buses plus one for
  the power board. Joint codes LL1-6, RL1-6, LA1-5, RA1-5; CAN IDs 11-16, 21-26, 31-35, 41-45.
- Power: RobStride power board does pre-charge, regen clamp, branch e-stop and telemetry. No bleeder module,
  no anti-spark switch. XT90-S key is the main switch. The top half on its stand may run tethered to the bench
  supply instead of the packs (`docs/build.md` section 12); legs never do.
- Computer: Intel N100 mini PC, Ubuntu 24.04. The old Jetson Nano is not used.
- Training: own PPO on CPU against MuJoCo (`sim/train`). Isaac Lab is not required.
- Modules: `spec.robot.Body` is the top module plus one lower module (LEGS, WHEELS, STAND). The hardware owns its
  body; everything above reads the joint set from it. The waist interface is defined once in `cad/waist.py`. Every
  lower module holds the base frame at `DIMENSIONS.working_height`. The daemon detects the module from which CAN
  ids answer; wheels are 19 and 29.
- Build order: bench kit and the stand, top half on the stand, legs. The wheeled base stays designed and
  optional (order 3) but is not planned.
- Falls: the workshop hoist carries the robot on every walk until a fall test passes on hardware. The simulation
  has contact only at the feet, so no fall can be proven in software.
- Grasping: side grasp from above at a 0.5 to 0.6 m table; jaw pads are the SO-101's faces; arms get gravity
  feed-forward. The MuJoCo renderer lives on its own thread (`sim.world.RenderThread`).

## Repo layout
`spec/` the one description of the robot. `cad/` CadQuery parts, assembly, checks, export. `sim/` MuJoCo model,
simulated actuators, training. `lowlevel/` driver, safety supervisor, control loop, daemon. `sysid/` bench
tools. `skills/` and `mcp_server/` what a model calls. `kinebench/` the benchmark. `ios/` the phone app. `tools/`
gates and generators. `tests/` everything.

## Rules
- The spec is the source of truth. CAD, simulation, driver, BOM, wiring and harness all read `spec/`. Change a
  number there, then rerun `cad.export --files`, `cad.check`, `tools.bom`, `tools.fixtures`, `tools.harness`,
  `tools.wiring`, `tools.arm_poses`, `tools.renders` and `TK1_REQUIRE_CAD=1 pytest`.
- CAD: CadQuery, millimetres. Design around the vendor STEP models (`tools.fetch_vendor`), never guessed
  dimensions. Actuator bolt circles are tested against those models. Mirror left and right from one script.
- Screw and dowel lengths are computed (`cad/lib/build.py`). Never hard-code one.
- Safety limits live only in `lowlevel/safety.py`. Only `SafeRobot` may send actuator commands.
- Log every part's weighed mass in `tools/mass_table.csv`.

## Current phase
Design complete and verified in simulation, legs, wheels and stand. Next: order 1 (bench kit), commissioning C1
to C4, then order 2 and the top half on its stand (C5 to C7).
