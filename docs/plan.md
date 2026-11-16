<img src="../assets/brand/total-kinematics-horizontal.svg" width="360" alt="Total Kinematics">

# TK1: the plan

The TK1 is Total Kinematics' first humanoid: a 1.04 m, 19.5 kg walking robot that Claude directs in plain language: walk to things, look at them,
pick them up. The design is complete. Every part is modelled, checked and exported for manufacture, the
software runs end to end against a physics simulation, and a trained walking policy passes the torque
gates. What is left is to buy, make, assemble and commission, in three orders with a gate before each.

![TK1](img/robot.png)

## The robot

| | |
|---|---|
| Height, width, depth | 1035 mm, 432 mm across the shoulders, 244 mm front to back |
| Mass | 19.5 kg in CAD, plus about 0.3 kg of fasteners |
| Actuated joints | 22 RobStride actuators: 6 per leg, 5 per arm |
| Other joints | Neck pan and tilt, two grippers: Feetech STS3215 bus servos |
| Power | Two 6S 5000 mAh LiPo packs in series: 44.4 V nominal, 222 Wh |
| Computer | Intel N100 mini PC, Ubuntu 24.04 |
| Sensing | Actuator encoders, current and temperature. BNO085 IMU. RealSense D435i depth camera. Colour stereo pair. Two wrist cameras. Gripper load. Speakerphone |
| Walking | Learned policy at 50 Hz over a 250 Hz control loop. Tested to 0.3 m/s forward, 0.15 m/s sideways, 0.6 rad/s turning |
| Grasping | Standing still, objects to 0.5 kg within reach of a shoulder |
| Cost | $7,960 before shipping and duty, $9,156 with 15% contingency (`docs/bom.md`) |

### Joints and actuators

| Joint | Actuator | Peak / rated / standstill N·m | Why this one |
|---|---|---|---|
| Hip yaw | RS02 | 17 / 6 / 6 | Light load, compact |
| Hip roll | RS03 | 60 / 20 / 13 | Carries the body sideways over one foot every step. An RS06 failed the torque gate (below) |
| Hip pitch, knee | RS03 | 60 / 20 / 13 | The two hardest-working joints in a squat |
| Ankle pitch | RS06 | 36 / 11 / 8 | Passes the walking gate with the trained policy's torque budget |
| Ankle roll | RS00 | 14 / 5 / 3.6 | Small. The foot is wide enough that roll torque stays low |
| Shoulder pitch and roll | RS02 | 17 / 6 / 6 | Hold a 0.5 kg object at full reach |
| Arm yaw, wrist roll | EL05 | 6 / 1.8 / 1.8 | Light, hang from their rear faces so the whole output flange drives |
| Elbow | RS00 | 14 / 5 / 3.6 | Holds the forearm level with 0.5 kg in hand |

Every rating comes from RobStride's manuals, and every bolt circle the brackets use is tested against
RobStride's STEP models (`tests/test_actuator_interfaces.py`).

### Colour stereo pair

The head carries an ELP-USB960P2CAM-V90: two synchronized colour sensors on one board, sending one
side-by-side frame over one USB cable. Its optical centres sit on the head's tilt axis line, 60 mm apart,
so tilting the head turns the eyes without swinging them. Claude can look through either eye now. The
RealSense supplies depth for `locate`. `skills/vision.py` already has stereo depth from the pair
(semi-global block matching). It is wired into `locate` once the pair is calibrated at step C9, because the
lens spacing and alignment are only known once the board is in hand. The head shell's window and slotted
mounts take any spacing from 40 to 70 mm. The simulated head renders both eyes, so the vision code runs in
simulation too.

## How it was checked

Each claim names the command that proves it. All of them run on a laptop.

| Claim | Evidence |
|---|---|
| Brackets fit the actuators | `pytest tests/test_actuator_interfaces.py`: every bolt and dowel circle found in the vendor STEP |
| Nothing collides | `python -m cad.check`: 55 poses, each joint swept through its range plus hard combined poses, 0 clashes |
| Every screw and dowel hole lines up | `cad.check` probes each actuator hole through the part that covers it, both sides. An injected 10 degree error is caught |
| Zero pins work | `cad.check`: each zero-pin path passes through two parts with the joints at zero |
| Screws and dowels are the right length | computed from each stack and thread depth in `cad/lib/build.py`, never typed in |
| Flat patterns are right | `pytest tests/test_sheet.py`: the unfolder matches the bend-allowance formula |
| Actuators hold the static poses | `python -m tools.torque_check` on the CAD masses: standing, single support, squats, reaching with 0.5 kg |
| The robot walks and the actuators cope | `python -m tools.walk_eval`: the policy through the real driver, supervisor and simulated CAN actuators. Tracks every commanded motion, starts from rest in every direction at the slowest speeds the skills send (0.15 m/s, and 0.3 rad/s turning in place), and every leg joint stays under rated torque / 1.3 RMS and peak torque / 1.2. 80 sampled walking poses replayed through `cad.check` collide nowhere |
| It survives disturbance | `walk_eval --stress`: walks 5 m in 20 s with each of a 60 N sideways shove every 4 s, a torso 1.5 kg heavier, a floor at friction 0.5, and actuators 15% weaker |
| The safety layer works | `pytest tests/test_safety.py`: every trip rule, a pulled CAN cable, the e-stop latch, low battery |
| Only the supervisor drives actuators | `pytest tests/test_safety_boundary.py` scans the source |
| Claude's path works | `pytest tests/test_skills.py`: stand, reach, pick refusals and `locate` finding the floor from a rendered depth image, all through the daemon's RPC |
| The BOM pays for everything | `pytest tests/test_bom.py`: every component in the CAD has a priced line |

## What changed from the 16 November plan, and why

The plan of 16 November (`docs/source/plan-2026-11-16.md`) fixed the goals and most choices. This design
keeps them and changes the following.

| Change | Why |
|---|---|
| Hip roll RS06 to RS03 | Standing on one leg, hip roll needs 15.3 N·m held against the RS06's 8 N·m standstill rating. The RS03 has 13, and walking RMS comes to 7 N·m |
| Leg structure: plate yokes instead of carbon tubes bonded into fittings | No bonding, no jigs, no 24-hour cures. Every joint is bolted and can be taken apart. Plates come laser-cut in days. The thigh plate holds both RS03 housings and is their heat sink |
| Bleeder module and anti-spark switch dropped | The power board pre-charges through its own resistor and clamps regen above the pack's full charge. The bleeder's 48 V mode only starts at 64 V, above the actuators' 60 V limit. An XT90-S key is the main switch |
| Wireless stop is an RC receiver and relay, checked twice | Losing the transmitter makes the receiver's failsafe close a relay across the power board's e-stop input, cutting motor power in hardware. The receiver's signal also goes to the IMU bridge, and the robot counts as stopped unless it says run, which covers an unbound or unpowered receiver. A plain wireless relay would cover neither |
| Grippers are the SO-101 follower gripper | A grasp policy trained on a desk SO-101 sees the same fingers and wrist camera |
| Colour stereo pair added | Asked for. It sits beside the RealSense, which stays for its depth |
| Training on a laptop CPU instead of Isaac Lab | MuJoCo's batched rollout trains a policy in about an hour on an M-series Mac. Isaac Lab and a GPU remain an option, not a requirement. Training and the robot share one observation definition, so they cannot drift |
| Mass 18 kg to 19.5 kg | Real vendor masses, the bigger hip roll actuator, aluminum throughout. The torque gates are run at the CAD mass, not the target |

## Phases and gates

| Phase | Spend | Build | Gate |
|---|---|---|---|
| 1. Bench | Order 1, about $1,260 | Power board, CAN hub, one RS03 and one RS02 on the bench plate | Simulated actuator matches the bench step response within 10%. No overheating after 10 min at rated torque. Regen clamp holds |
| 2. Lower body | Order 2, about $4,170 | One leg on a stand first, then both legs, pelvis, torso, power and computer | Walks 5 m ten times in a row in the harness, slack. E-stop and RC failsafe both stop it |
| 3. Whole robot | Order 3, about $2,530 | Arms, grippers, head, cameras | Grasps on command. "Bring me the bottle" from 3 m succeeds 7 times in 10 |

The details of every step are in `docs/build.md`, section 8.

### Timeline

At about 10 hours a week, and with RobStride's usual 1 to 3 weeks from China:

| Phase | Waiting on parts | Building and testing | Done by |
|---|---|---|---|
| 1. Bench | 2 to 3 weeks | 2 weeks | week 5 |
| 2. Lower body | 2 to 3 weeks (machined parts and actuators overlap) | 6 to 8 weeks: one leg on the stand, then both, then walking in the harness | week 16 |
| 3. Whole robot | 2 weeks | 4 to 6 weeks: arms, head, grasping, Claude | week 24 |

The part that takes longest is not in the table: retraining the walking policy on the measured actuator
dynamics after C4, and closing the gap between simulation and the real robot at C7 and C8. Budget extra weeks
there before anywhere else.

## What only hardware can prove

These are designed for and checked as far as a simulation can, but stay open until the step named.

| Unknown | Settled at |
|---|---|
| Real actuator friction, rotor inertia and delay. The simulation uses placeholders until then | C4: `sysid.fit` writes the measured values, then retrain |
| Two details of the power board's telemetry the manual leaves ambiguous. The driver reads either byte order | C2 |
| Real part masses | Weigh on arrival. Retrain if they differ from CAD by more than 10% |
| The policy on the real robot. Simulation-to-reality gap | C7 and C8, in the harness |
| Stereo depth quality with the ELP pair | C9. The RealSense covers depth meanwhile |
| Feetech packet layout against a physical servo | C5 |
| Grasping a real object. `pick` is scripted (approach, close, lift) and has only been checked for its refusals and for reporting an empty hand. A learned grasp (record demonstrations with LeRobot, train ACT) is the next phase of work, not part of this package | C9 |
| The power board's behaviour with the RC relay at power-up | C1 |
| Stereo calibration and the stereo depth fallback | C9 |
| USB bandwidth with all cameras running. Mitigation: lower the wrist cameras to 640 x 480 MJPEG | C9 |

## Risks

| Risk | What limits it |
|---|---|
| The policy walks in simulation but not on the robot | Bench system identification before the legs exist. Domain randomization of friction, gains, armature, mass, delay and pushes. One leg on a stand before two. A harness for every walk |
| Actuators overheat while standing | Sized on standstill ratings, not the rotating ones. Every housing bolts to aluminum. The supervisor tracks each joint against the vendor's overload curve |
| A fall or battery fault | Harness gantry. Hardware e-stop and RC failsafe on the power board. Fused pack. LiPo bag. Low-battery limits |
| Time | Three orders with gates, so a pause never leaves a pile of unused parts |
| Lead times and import charges | Quote RobStride direct for one shipment before order 2 |
| Hip yaw and hip roll carry the leg's bending load through their own output bearings | RobStride publishes no moment rating. Ask in the quote email. If it is low, add an outboard support bearing to L01 and L02, as the pitch joints already have |
