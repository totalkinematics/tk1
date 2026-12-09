<img src="../assets/brand/total-kinematics-horizontal.svg" width="360" alt="Total Kinematics">

# tk1: the plan

The tk1 is Total Kinematics' first humanoid, a 1.12 m robot that any model can drive. The model sees through the
robot's cameras and depth and acts by calling the robot's tools over MCP: look, walk or drive to things, pick them
up, put them down. It is built in modules. The top module (torso, arms, head, power and
computer) bolts at the waist onto one of three lower modules: a stand, a wheeled base, or legs. The top half gets
built first, so the robot works and can be shown long before it walks.

The design is complete and checked in simulation. Every part is modelled, checked and exported for manufacture.
The software runs end to end against a physics simulation, with each lower module. A trained walking policy passes
the torque gates. Pick and place work on simulated contact physics with the gripper's real jaw faces. What is left
is to buy, make, assemble and commission, in four orders with a gate before each.

![tk1](img/robot.png)

## The robot

| | |
|---|---|
| Height, width, depth | 1120 mm on straight legs to the top of the phone (1040 mm without it), 432 mm across the shoulders, 244 mm front to back |
| Mass | 21.8 kg on legs in the CAD: 20.99 kg of parts and 0.80 kg of fasteners, against a budget of 21.88 kg; the parts include 0.45 kg held in reserve for the leg fixes decided for order 4. The top module alone is 9.7 kg |
| Lower modules | Stand, wheeled base or legs. All three hold the waist at the same height, so every view, reach and skill is the same on each |
| Actuated joints | RobStride actuators: 5 per arm, 6 per leg, or 2 driving wheels |
| Other joints | Neck pan and tilt, two grippers: Feetech STS3215 bus servos |
| Power | Two 6S 5000 mAh LiPo packs in series, in the torso: 44.4 V nominal, 222 Wh. On the stand, the top half can run tethered to the bench supply instead (`docs/build.md`, section 12) |
| Computer | Intel N100 mini PC, Ubuntu 24.04, in the torso |
| Sensing | Actuator encoders, current and temperature. BNO085 IMU. RealSense D435i depth camera. Colour stereo pair. Two wrist cameras. Gripper load. Speakerphone. Optionally an iPhone 16 Pro on the head: a face, a rear view, rear depth and tracked odometry |
| Walking | Learned policy at 50 Hz over a 250 Hz control loop. Tested to 0.3 m/s forward, 0.15 m/s sideways, 0.6 rad/s turning |
| Driving | 0.5 m/s and 1 rad/s on the wheeled base, ramped so no command can tip it |
| Grasping | Standing still. Objects 1 to 7 cm wide and up to 0.5 kg, taken around the middle from above, at a table 0.5 to 0.6 m high |
| Cost | $9,952 at sellers' prices for the planned build without the wheeled base, $10,689 with it. At the door, as `tools.bom` computes it from stated estimates of duty, shipping and 7% sales tax: about $11,084 landed, $11,860 with tax, and $13,639 with 15% contingency, the cash to set aside (`docs/bom.md`; how far to trust it, `docs/build.md` section 2) |

### Mass budget

Every group of the robot stays under its cap: `spec.robot.MASS_BUDGET` holds the caps and `tests/test_mass.py` checks
the CAD masses against them. Caps move between groups, and the total changes only by a decision recorded here. It
was 21.15 kg, what the actuators were first sized for, until 2026-11-21 (below). On 2026-11-19 structure took 0.45 kg for the structure review's
fixes (0.125 in side pans, deeper counterbores, the eye nut mount): 0.20 kg from hardware and 0.25 kg from the head,
each of which used under half its cap. The fasteners, never counted until then, got their own 0.79 kg group: 0.44 kg
from the groups whose masses are vendor figures and 0.35 kg back from structure, which stood at 5.50 kg.

On 2026-11-21 the total went to 21.88 kg (Fable R4 R4-ST-4, R3-PW-1). The budget now counts what is decided, not
only what is drawn. Structure's cap is 5.89 kg: 5.43 kg in the CAD plus a 0.45 kg reserve for the leg fixes decided
for order 4 (the pelvis plate at 0.25 in, the hip yaw bracket's flange, ring and web), which
`spec.robot.STRUCTURE_RESERVE_KG` adds to those parts' masses, so the simulation's link inertias and every gate that
reads them carry it (0.02 kg moved from head 0.23 -> 0.22 kg and electronics 1.66 -> 1.65 kg to structure 5.87 -> 5.89 kg
when the legged CNC RS00 housing walls on A03 and L10 thickened to 6.70 mm for ISO 2768-m >6..30 mm — shifting A11's
elbow output adapter from 6.95 to 7.30 mm and L08/L09 by +0.35 mm, alongside W05 on the wheeled base — leaving the
21.88 kg total unchanged). Electronics' cap is 1.65 kg, for parts that were bought and wired but had no place or mass in
the CAD: the Class T pack fuse block on its DIN rail (98 g where the bench's 50 g MAXI holder was drawn), the servo
converter on its carrier (56 g: a board-mount Mean Well RSDW60G-12 replaces the 216 g DDR-60L-12), the stop delay
relay, the USB hub's converter, the phone's PD module, the servo feed's fuse holder and the speakerphone (0.26 kg
together, all estimates until weighed; the speakerphone's 150 g is a purchase limit). No other cap moved. The 0.73 kg
is 3.5% more robot: the walking policy was retrained for that budget (the carry retrain, 2026-11-21: the gate table
below holds its numbers), and the live CAD weighs 21.79 kg, where `tools.torque_check` and `tools.walk_eval` run.

| Group | Cap (kg) |
|---|---|
| leg_actuators | 8.03 |
| arm_actuators | 3.12 |
| structure | 5.89 |
| battery | 1.50 |
| electronics | 1.65 |
| head | 0.22 |
| phone | 0.21 |
| grippers | 0.28 |
| hardware | 0.18 |
| fasteners | 0.80 |
| **Total** | **21.88** |

### Modules and the waist

The torso's side pans end in four tabs. Each lower module presents the same top plate: four M4 holes with PEM
steel clinch nuts at the same positions, defined once in `cad/waist.py`. Swapping a lower module takes four screws
and, for legs or wheels, two leg-trunk connectors. The IMU, battery, power board and computer all ride in the top
module, so nothing else moves.

The robot finds out which module it has: at start-up the daemon asks which actuators answer on the leg buses.
Legs answer on ids 11 to 16 and 21 to 26, wheels on 19 and 29, the stand on none. A module that answers only in part
is reported as a wiring fault. `config/robot.yaml` can pin the expected module, and the daemon refuses any other.

| Module | Parts | What it is for |
|---|---|---|
| Stand | Two laser-cut plates, a T-slot column with four corner brackets and a 2 x 2 ft plywood base board, about $181 | The first working robot: arms, head, cameras, a model driving it over MCP, KineBench. Demos at a table. Reaching 0.45 m out with 0.5 kg moves the centre of mass about 4 cm; the tip edge is the base board's, 30.5 cm away |
| Wheeled base | Chassis plate, two RS00 in machined mounts, laser-cut wheels with O-ring tyres, two ball casters, the stand's column and top plate | Moving around before the legs work. Optional, and not planned: the legs come straight after the top half |
| Legs | Pelvis plate, hip yaw to ankle roll, 12 actuators | The goal |

### The phone

An iPhone 16 Pro sits on top of the head, in landscape, screen forward: the tk1's face. The model driving the robot
sets its expression and a caption with `show_face`, and its front camera sees the people in front of it. It is
extra, not required: the robot runs without it, and the head's RealSense stays the camera `look` and
`locate` use, with the stereo pair as a second view for the model.

Because nothing is behind it, its rear cameras and LiDAR look backward over the robot's shoulders. That gives the
robot a rear view (`look("rear")`), and depth behind it: backing up, `walk_to` stops for anything within 0.4 m of the
robot's back that the LiDAR sees. It looks level from head height, so at that range it sees things about 0.8 m tall
and up, such as people, walls and furniture, not a low box on the floor. ARKit tracks the phone as it moves, whichever way the camera faces, and maps the room as it goes.
Through the head's pan and tilt, that is where the robot's base is. `walk_to` steers on the measured position
whenever tracking is good, instead of adding up the speeds it commanded: in simulation, with perfect tracking, the
wheeled base lands within 2 cm of a goal 0.9 m away, against 13 cm by dead reckoning. On the robot it is as good as
ARKit's tracking, typically a centimetre or two indoors; commissioning step C9 checks it against a tape measure. The two rear lenses sit too close together for useful stereo,
and do not need to: LiDAR measures depth directly. One ARKit session runs world tracking on the rear camera and face
tracking on the front at the same time. Apple supports world tracking with front face tracking together; adding LiDAR
depth to that same session is not documented either way, so the app checks what the phone supports at start-up.

The phone frame is part of the head shell, printed with it. Its lips, sized from Apple's dimensional drawing, stay
off the display and clear of the camera plateau. The app is `ios/TK1Face`; it talks to the robot's computer over
the local network.

### Computers

The robot's own computer stays the N100 mini PC. It runs on the robot's 12 V rail, runs Linux with SocketCAN for
the five CAN buses, weighs about 0.4 kg, and costs $339. A Mac mini cannot replace it: it needs mains power, and
macOS has no SocketCAN.

The M1 Mac mini with 8 GB is enough for everything else. Use it as the station that runs the MCP client a model
drives the robot through (Claude Code, or any other), the MCP connection over SSH, simulation, KineBench and training.
Training at full size peaks at 613 MB of memory on this MacBook (measured, 2,048 environments). An M1 runs it
roughly half as fast as the M5 Pro used here, so a full training run takes about two hours instead of one. There is
no need to buy a new Mac mini for the tk1.

### KineBench

KineBench measures how well general-purpose frontier models (Claude, Gemini, GPT) generalize to operating a robot
body: seven seeded tasks in simulation, where a model perceives through the tk1's MCP tool replies (photos, depth to
metres, status) and acts through its tool calls, scored on what happens in the world. It also tells us which model
should drive the tk1. `docs/kinebench.md` explains it.

### Joints and actuators

| Joint | Actuator | Peak / rated / standstill N·m | Why this one |
|---|---|---|---|
| Shoulder pitch and roll | RS02 | 17 / 6 / 6 | Hold a 0.5 kg object at full reach |
| Arm yaw, wrist roll | EL05 | 6 / 1.8 / 1.1 | Light, hang from their rear faces so the whole output flange drives |
| Elbow | RS00 | 14 / 5 / 3.6 | Holds the forearm level with 0.5 kg in hand |
| Wheels | RS00 | 14 / 5 / 3.6 | Under 1 N·m to drive; the same actuator as the elbow |
| Hip yaw | RS02 | 17 / 6 / 6 | Light load, compact |
| Hip roll | RS03 | 60 / 20 / 13 | Carries the body sideways over one foot every step. An RS06 failed the torque gate |
| Hip pitch, knee | RS03 | 60 / 20 / 13 | The two hardest-working joints in a squat |
| Ankle pitch | RS06 | 36 / 11 / 8 | Passes the walking gate with the trained policy's torque budget |
| Ankle roll | RS00 | 14 / 5 / 3.6 | Small. The foot is wide enough that roll torque stays low |

Every rating comes from RobStride's manuals, and every bolt circle the brackets use is tested against
RobStride's STEP models (`tests/test_actuator_interfaces.py`).

### Colour stereo pair

The head carries an ELP-USB960P2CAM-V90: two synchronized colour sensors on one board, sending one side-by-side
frame over one USB cable. Its optical centres sit on the head's tilt axis line, 60 mm apart, so tilting the head
turns the eyes without swinging them. The RealSense supplies depth for `locate`, and `look` returns its photo by
default, so `locate` takes the pixels the model was shown. The pair is for the model's eyes. `skills/vision.py` has
stereo depth from it, but no tool or commissioning step calibrates the pair, so it is no fallback for the RealSense: if
the D435i is late, the top-half gate waits on it. Order the D435i the day the bench gate passes.

## How it was checked

Each claim names the command that proves it. All of them run on a laptop.

| Claim | Evidence |
|---|---|
| Brackets fit the actuators | `TK1_REQUIRE_CAD=1 pytest tests/test_actuator_interfaces.py`: every bolt and dowel circle found in the vendor STEP |
| Nothing collides | `python -m cad.check`: every joint swept through its range plus hard combined poses, and the stand and wheeled base under the top module, arms down and reaching. 0 clashes |
| Every screw and dowel hole lines up | `cad.check` probes each actuator hole through the part that covers it. An injected 10 degree error is caught |
| Screws and dowels are the right length | computed from each stack and thread depth in `cad/lib/build.py`, never typed in |
| Actuators hold the static poses | `python -m tools.torque_check` on the CAD masses: standing, one leg, squats, and the arm poses the skills hold with 0.5 kg, swept by `python -m tools.arm_poses`. Every row passes (exit 0): with single-support hip roll clamped to the spec's 0.15 rad adduction stop, walking on the right leg with 0.5 kg carried in the left hand puts hip roll's cyclic figure at 12.49 N·m against the RS03's 13.00 N·m continuous rating (96% — tight margin worth verifying on hardware) |
| The robot walks and the actuators cope | `python -m tools.walk_eval`: the policy through the real driver, supervisor and simulated actuators. Tracks every commanded motion, starts from rest in every direction at the slowest speeds the skills send, and every leg joint is judged against rated torque / 1.3 RMS and peak torque / 1.2 on the torque each drive applies in every physics step, empty-handed and with 0.5 kg in each hand. The walking poses replayed through `cad.check` collide nowhere. Met by the shipped policy, retrained at 21.75 kg with a cost on the torque of every physics step, 0 to 0.6 kg in either hand and a reward for stopping in the default stance: the knee peaks at 28.0 N·m (the limit is 60 / 1.2 = 50; the policy before it reached 51.9), with 0.5 kg in either hand the ankle roll runs at most 1.44 N·m RMS (limit 5 / 1.3 = 3.85; before, 3.91), and the stand after a carry holds every leg joint under its standstill rating / 1.3, the nearest an ankle pitch at 5.28 N·m against 6.15 (`tests/test_walk_eval.py`, `tests/test_settle.py`) |
| It survives disturbance | `walk_eval --stress`: walks 5 m in 20 s with each of a 60 N sideways shove every 4 s, a torso 1.5 kg heavier, a slippery floor, and actuators 15% weaker |
| Pick and place work | `TK1_REQUIRE_CAD=1 pytest tests/test_grasp.py`: the jaw pads match the SO-101's faces in the vendor model; a bottle in the left hand and a block in the right are picked up, carried and stood upright within 2 cm |
| The arms hold where they are sent | gravity feed-forward from the CAD masses: within a milliradian on the stand (`tests/test_modules.py`) |
| The wheeled base drives and cannot be tipped | `pytest tests/test_wheels.py`: drives and turns as commanded, steers to a goal off to the side, and neither a safety trip nor a full reversal at 0.5 m/s tilts it 5 degrees |
| The robot knows its lower module | `tests/test_modules.py` and `tests/test_wheels.py`: legs, wheels and stand are told apart from which actuators answer; a half-answering module is a fault |
| The phone link works | `pytest tests/test_phone.py` against a stand-in for the app; the iOS app typechecks against the iOS 27 SDK |
| The phone's tracking gives the robot's position | `tests/test_phone.py` recovers the base's pose from the camera's ARKit pose through the neck exactly; `tests/test_wheels.py` lands `walk_to` within 4 cm with it (13 cm without) |
| The rear cameras see behind it | `tests/test_wheels.py`: backing toward a crate, the robot sees it with the phone's rear LiDAR and stops short |
| KineBench tasks are fair | `pytest tests/test_kinebench.py`: every task is solved by an oracle and failed by an agent that does nothing |
| A model can do it by seeing | `kinebench`'s `seer` baseline knows nothing but the instruction: it tilts the head, finds the object by colour, `locate`s it and picks. It succeeds in 3 of 6 `pick-named` scenes; a test holds one of them |
| The safety layer works | `pytest tests/test_safety.py`: every trip rule, a pulled CAN cable, the e-stop latch, low battery |
| Only the supervisor drives actuators | `pytest tests/test_safety_boundary.py` scans the source |
| The BOM pays for everything | `TK1_REQUIRE_CAD=1 pytest tests/test_bom.py`: every component in the CAD has a priced line |

## What changed from the 16 November plan, and why

The plan of 16 November (`docs/source/plan-2026-11-16.md`) fixed the goals and most choices. This design keeps
them and changes the following.

| Change | Why |
|---|---|
| Top half first, on a stand | A robot that works and can be shown months before the legs walk. The bench kit is one of each arm actuator, which go into the arms afterwards, plus the legs' spare RS03: C4 measures an RS03 before the legs order is paid for, and it stays the legs' spare |
| Lower modules at a waist | Legs, wheels and stand swap with four screws. One interface, defined once, with steel clinch nuts so it survives many swaps |
| A wheeled base | Asked for. Two RS00, the elbow's actuator; laser-cut wheels with O-ring tyres; no new driver |
| IMU in the top module | It used to sit on the pelvis plate, which leaves with the legs. It now sits face down on a printed carrier, T07, on the battery tray's free end |
| iPhone 16 Pro on top of the head | Asked for: the screen is the robot's face, and the rear cameras see behind it. Nothing is behind it there, so the rear cameras and LiDAR work; ARKit's tracking gives measured odometry. Below the eyes it would hit the chest when the head tilts down to see a table, and on the chest its cameras would face the torso |
| Grasping redesigned | The first `pick` had never held anything: the simulated hands had no contact shapes, and the gripper's open direction ran through its own fixed jaw. Now the jaws are the SO-101's real faces, the hand comes down from above with the jaws level, and tests prove the grasp |
| RealSense pitched 25 degrees down in the head | With the neck tilted fully down, a level camera saw the table only from 0.29 m ahead, where the arms barely reach. Pitched, it sees from straight below to 0.8 m ahead. Found by the `seer` baseline |
| Table height 0.55 m | The tk1 is child-sized. At a 0.75 m table, objects sit 10 cm below the shoulder, where this arm cannot point the hand down |
| KineBench | Asked for: it measures how well general-purpose frontier models generalize to operating a robot body. It also picks which model drives the tk1 |
| Hip roll RS06 to RS03 | Standing on one leg, hip roll needs 15.3 N·m held against the RS06's 8 N·m standstill rating. The RS03 has 13 |
| Leg structure: plate yokes instead of carbon tubes bonded into fittings | No bonding, no jigs, no 24-hour cures. Every joint bolts and comes apart |
| Bleeder module and anti-spark switch dropped | The power board pre-charges and clamps regen itself. An XT90-S key is the main switch |
| Wireless stop: RC receiver and relay, checked twice | Losing the transmitter cuts motor power in hardware, and the robot counts as stopped unless the receiver says run |
| Grippers are the SO-101 follower gripper | A grasp policy trained on a desk SO-101 sees the same fingers and wrist camera |
| Colour stereo pair added | Asked for. It sits beside the RealSense, which stays for its depth |
| Actuators from RobStride's Amazon store | Every RobStride actuator is sold by RobstrideDynamics on Amazon, shipped by Amazon and in stock: $3,950 for the planned 24, and $4,210 for all 26 with the wheeled base's two, against $4,711 at RCDrone before about 41.5% import duty ($6,670 landed), and 2 to 5 days instead of 10 to 25. The rule for every line: buy on Amazon when it is within 15% or $10 of the cheapest landed option and arrives at least a week sooner, because Prime returns are easy |
| Training on a laptop CPU instead of Isaac Lab | MuJoCo's batched rollout trains a policy in about an hour on an M-series Mac |

## Phases and gates

| Phase | Order | Build | Gate before the next order |
|---|---|---|---|
| 1. Bench | 1, about $3,280 | Power board, CAN hub, the mini PC, the bench power path with its key and fuse, one RS02 and the legs' spare RS03 on the bench plate, one RS00 and one EL05 for the power-cycle angle check, the IMU bridge on the bench, RC stop wired, the stand assembled | `sysid.fit` prints PASS or PASS WITH NOTE for the RS02 and the RS03: the fitted actuator model explains the bench step log within 40% of its RMS torque (over 20% is a note, until real logs set the limit), and the RS03 sits inside the ranges the walking policy was trained on. Neither overheats at its stall torque, held until the temperature settles. Regen clamp holds. The proof-load across the axis is on record: 40 N·m on the RS03 and 20 N·m on the RS02 |
| 2. Top half | 2, about $3,500 | Torso, power, computer, arms, grippers, head, cameras, the phone on the head, on the stand | On the stand at a table, a model driving it over MCP picks up a named object and stands it on a pad, 7 times in 10. E-stop and RC stop both damp it, then cut motor power, with no wiring fault. Before order 4 also: the RS03 and one RS06 hold their walking torque on their own leg plates (C4b), and the CAN hub passes a full robot's traffic |
| 3. Legs | 4, about $3,170 | One leg hanging in the workshop hoist first, then both legs and the pelvis plate | Walks 5 m ten times in a row in the harness, slack, standing between laps until `status` allows the next walk (the ankle pitch's overload allowance, `docs/build.md` section 9). Then "bring me the bottle" from 3 m, 7 times in 10 |
| Wheeled base (optional, not planned) | 3, about $740 | The wheeled base | Drives to a table 3 m away and picks up the bottle, 7 times in 10 |

The details of every step are in `docs/build.md`.

### Timeline

At about 10 hours a week, with RobStride's actuators 2 to 5 days from its Amazon store and RCDrone's carts 10 to 25 days from Shenzhen:

| Phase | Waiting on parts | Building and testing | Done by |
|---|---|---|---|
| 1. Bench | 2 to 3 weeks | 3 to 4 weeks (28 to 36 h): the stand, prints, the power path, the mini PC, C1 to C4 | week 6 to 7 |
| 2. Top half | 2 to 3 weeks, ordered the day the bench gate passes, the actuators when the machined parts ship | 7 to 10 weeks (70 to 100 h): arrival checks, torso and power, harness, arms, head and phone, C5 to C7, grasp tuning, a model driving it over MCP | week 16 to 20 |
| 3. Legs | 2 to 3 weeks, ordered once the top-half gate passes | 6 to 8 weeks: legs built, one leg in the hoist, then both | week 28 to 32 |
| 4. Retrain and close the sim-to-real gap | none | Starts in phase 2 with the bench's measured actuator dynamics: refit the simulated actuators, retrain the walking policy, then walk in the hoist and retrain again until the legs gate passes | week 40 to 60 |

These are one person's weeks at 10 hours a week. Phase 4 is the longest and the least certain: it is the one most
likely to run past its range, so it starts as early as the bench data allows, not after the legs are built.
A second person mostly shortens phases 2 and 3, not phase 4.

## What only hardware can prove

| Unknown | Settled at |
|---|---|
| Real actuator friction, rotor inertia and delay. The simulation uses placeholders until then | Bench, then retrain before the legs |
| Grasping a real object. Simulated pick and place are proven; real friction, real jaw compliance and real camera error are not | Top-half gate |
| The wheels on a real floor. Tyre grip, caster load and the floor's bumps | Wheels gate |
| Two details of the power board's telemetry the manual leaves ambiguous: the voltages' byte order and the current field's bits. The driver reads the voltages low byte first, by one constant (`lowlevel.powerboard.VOLTS_ORDER`); the wrong order reads 48.0 V as 491.7 V | C2: both the voltage byte order and the 29-bit `can_id` current bit-slice are read from `logs/power/c1_raw.csv` against a meter and recorded, and `lowlevel/powerboard.py` is updated if the board uses high-byte-first or bits 0 to 15 before C4 and before the packs go in |
| Real part masses | Weigh on arrival. Retrain if they differ from CAD by more than 10% |
| The policy on the real robot | Legs, in the harness |
| Whether the ankle pitch RS06 survives walking. In simulation it runs at 3.5 N·m (right) to 4.1 N·m (left) RMS on the 600 s continuous walk and 3.2 to 4.4 N·m RMS carrying 0.5 kg against an 8 N·m standstill rating since the carry retrain, and a 10-minute continuous walk uses none of the supervisor's overload allowance; it sits on a plate a third the size of the vendor's. Whether the real drive is stricter or more forgiving than that tally is unknown | C4b, on one RS06 and an L08 plate bought with order 2. Until then the legs gate walks in laps and stands between them until `status` allows the next walk |
| Stereo calibration, if the pair's depth is ever wanted: no tool or step exists yet | Top half, optional |
| The phone app on an iPhone. It typechecks; it has never run. Whether one ARKit session gives world tracking, LiDAR depth and front face tracking at once | Top half, on day one |
| The phone's odometry against a tape measure: ARKit's axis conventions and the camera offset are modelled, not measured | C9 |
| Vendor facts checked on 2026-11-18. The AS568-431 is 132.72 mm by 6.99 mm, as the wheel's groove assumes. Pololu rates the 2692 caster for robots up to about 10 lb and it stands 29 mm tall; `cad/wheels.py` sets `CASTER_HEIGHT = 30 mm` (`1 mm` ball-to-floor clearance unshimmed), while upgrading to a higher-load caster remains open before order 3. SendCutSend's M4 clinch nut is the S-M4-0, now in `cad/waist.py` with its catalog dimensions. SendCutSend stocks no 4 mm 6061: the five laser parts once drawn in it are 0.160 in and go to Xometry, as `tools.bom` routes them | Verify caster load rating before order 3 |
| USB bandwidth with every camera running. The stereo board and both wrist cameras are asked for MJPEG, the wrists at 640 x 480 (`skills/vision.py`), and C7 opens every camera in one process. If the second wrist camera still does not fit the hub's USB 2 upstream, that is a stop and a change of port | Top half (C7) |
| Whether `sysid.bench power-clear` restores motor power after a stop, or the board needs its input power reapplied as its manual says. If it never works, the mini PC's converter moves ahead of the XT90-S key on its own switch, so a stop never cuts the computer | C1 |

## Risks

| Risk | What limits it |
|---|---|
| The policy walks in simulation but not on the robot | Bench system identification first. Domain randomization in training. One leg on a stand before two. A harness for every walk |
| Grasping is less reliable than in simulation | The skill reports an empty hand rather than claiming success. A learned grasp (LeRobot demonstrations, ACT) is the next step if scripted grasps fall short |
| Actuators overheat while standing | Sized on standstill ratings. Every housing bolts to aluminium. The supervisor tracks each joint against the vendor's overload curve |
| A fall or a battery fault | The workshop hoist, drop-tested with sand first. Hardware e-stop and RC stop. Fused pack. LiPo bag. Low-battery limits |
| The wheeled base tips | Commands ramp at 0.5 m/s². On a trip the wheels coast instead of braking. Tested at full speed |
| Hip yaw and hip roll carry the leg's bending load through their own output bearings | RobStride publishes no moment rating. The email asks for it for all five models and goes with order 1, before order 2 buys the rest of the arm actuators. C4a proof-loads the spare RS03 at 40 N·m and the RS02 at 20 N·m across the axis in order 1; that covers walking, not a 60 N shove (62 N·m on the hip roll). If either answer is low, add an outboard bearing before order 4 |
| The power board and the CAN hub are single parts from one seller, 10 to 25 days away | Neither has a second source or a spare in the BOM. If one fails, the bench or the robot stops for about a month. Decide at the bench gate whether order 2 adds a spare of each, $178 and $91 before duty |
| The D435i is late or out of stock | The top-half gate waits on it, and nothing stands in for it. Check its stock at the reseller before the bench gate is called passed, and order it that day |
| Time | Four orders with gates, so a pause never leaves a pile of unused parts, and the robot is useful from phase 2 |
