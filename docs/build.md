# TK1 build guide

From ordering parts to a robot that stands, walks and picks things up. Read `docs/plan.md` first for why
the robot is built this way. Every number below comes from the spec or the CAD, and the generated files
it points to (`cad/out`, `docs/bom.md`, `docs/harness.md`) are rebuilt by the commands in section 1.

![TK1](img/robot.png)

## 1. Regenerate the build files

Run these on any computer with `uv` installed, before every order, so the files match the code you have.

```sh
uv sync --extra cad
uv run python -m tools.fetch_vendor          # RobStride and SO-101 models, checked by SHA-256
uv run python -m cad.export --files          # STEP, DXF, drawings, parts/fastener/component lists
uv run python -m cad.check                   # clash sweep and bolt-hole probes. Must print 0 problem(s)
uv run python -m tools.bom                   # docs/bom.md and bom/bom.csv
uv run python -m tools.harness               # docs/harness.md
uv run pytest                                # every check in the repo
```

`cad/out/parts.csv` lists every custom part with its material, process, quantity, size, mass, notes and
files. `cad/out/fasteners.csv` totals every screw, dowel and nut. `cad/out/drawings/<ID>.png` shows each
part from four sides.

## 2. Orders

Three orders, each placed only after the previous phase passes its gate (section 9). Prices, links and
which prices are estimates are in `docs/bom.md`.

| Order | When | What | Cost |
|---|---|---|---|
| 1 | Now | Bench kit: one RS03, one RS02, CAN hub, power board, bench supply, e-stop, RC radio and relay, wiring, bench fixtures, tools | about $1,260 |
| 2 | Bench gate passed | The other 10 leg actuators and a spare RS03, all leg, pelvis and torso parts, computer, IMU, batteries, power wiring, harness gantry | about $4,170 |
| 3 | Lower-body gate passed | Arm actuators and a spare RS02, arm and head parts, cameras, servos, grippers, speakerphone, arm and head leads | about $2,530 |

Total about $7,960 before shipping and duty, $9,156 with 15% contingency.

Before order 2, email RobStride for a quote on the remaining 22 actuators in one shipment. It is often
cheaper than the per-unit listing and avoids three import clearances.

## 3. Getting the custom parts made

| Process | Vendor | Upload | Settings |
|---|---|---|---|
| CNC | JLCCNC | `cad/out/step/<ID>_L.step` and `_R.step` | 6061-T6, bead blasted, no anodizing. Paste the part notes from `parts.csv` into the order notes: threads, H7 bores |
| Laser | SendCutSend | `cad/out/dxf/<ID>_L.dxf` and `_R.dxf` | 6061-T6 or 5052-H32 at the thickness in `parts.csv`. Add their countersinking and tapping services on the holes the notes name |
| Sheet | SendCutSend | `cad/out/dxf/<ID>.dxf` | Bending service, 5052-H32. The flat patterns use SendCutSend's own bend radius and K-factor for each thickness, from their bending calculator. Bend lines are on layer BEND, all bends 90 degrees. Upload the DXF, not the STEP: the folded models have sharp corners, which their app rejects |
| MJF | JLC3DP | `cad/out/step/H01.step`, `H02.step` | MJF PA12, natural grey |
| Print | makerspace | `cad/out/step/X02.step`, `X03`, `X06`, SO-101 gripper files | PETG or PA6-CF, 5 walls, 40% gyroid. Dry nylon first |

Parts marked "left and right mirror pair" need both files. They are mirror images, not copies.

When they arrive, check before assembly:

1. Hold each part over its drawing in `cad/out/drawings` and count holes.
2. Every bore marked H7 accepts its bearing or dowel with thumb pressure, no wobble.
3. Ream the foot's (L14) 19 mm bearing bore to 19 H7 after bending. Bending distorts it.
4. Weigh every part and write the mass into `tools/mass_table.csv` (`weighed_g` column). `cad.export` keeps what you write there.

## 4. Hardware standards

- Screws: 12.9 socket heads and 10.9 flat heads, M3 and M4, the lengths in `fasteners.csv`. The CAD picks
  each length so it engages at least one diameter and stops 0.6 mm short of the bottom of the actuator's thread.
  A screw that bottoms out before it clamps means the wrong length came out of the bag.
- Torque: M3 into actuator housings 1.2 N·m, M4 into actuator housings or outputs 2.8 N·m, M6 idler axles
  4 N·m. Use a torque screwdriver. Loctite 243 on every screw into metal, then a paint-pen line.
- Dowels: ISO 2338 m6, pressed into the actuator's output holes first, then the part slides over them.
  Lengths come from the geometry. Never substitute a longer one: it bottoms out and the part will not seat.
- Every actuator housing bolts to aluminum. No plastic is clamped against an actuator anywhere.

## 5. Bench fixture (order 1)

X01 is a 6.35 mm 6061 plate that stands in two printed feet (X03) on four M5 x 70 bolts. It holds one RS03
or one RS02 on the same centre. X02 bolts to the output and clamps a 25 x 6 mm flat bar; weights hung on
the bar load the actuator with a known torque (torque = mass x 9.81 x distance from the axis).

## 6. Assembly

Build each limb from its far end inward. Before any actuator goes into a part, it has passed bench
commissioning (C3 and C4 in section 8), has its CAN ID set, and has the joint code written on its housing.

### Leg (L01 to L15), twice

![Leg](img/leg.png)

The leg is plate yokes around the actuators. The two RS03 housings of hip pitch and knee bolt to one
thigh plate (L03), which is also their heat sink. Each pitch joint is driven on one side and carried on a
626 bearing and an M6 axle on the other, so the actuator output carries torque and the bearing carries
the side load.

1. **Foot.** Bond the neoprene sole (L15) to the foot (L14) with contact cement. Press the F626 flanged
   bearing into the rear tab from behind.
2. **Ankle block.** Bolt the RS00 (ankle roll, LL6) to the front plate L10 with 6 M3 flat heads. Bolt the
   RS06 (ankle pitch, LL5) to the drive side L08 with 8 M3 flat heads. Join L08, L09, L10 and L11 with
   8 M3 x 12 flat heads into the edge-tapped holes of L10 and L11.
3. **Ankle roll.** Press 3 dowels into the RS00 output, fit the L13 adapter, then the foot's front tab, with
   6 M3 socket heads. At the rear, an M6 x 16 axle with a 1.0 mm shim passes the F626 into L11.
4. **Shin.** Fit L12 to the RS06 output with dowels, then the shin drive plate L06. Build the idler plate
   L07 with two 626 bearings and join the plates on three 70 mm standoffs. The ankle pitch idler axle goes
   into L09.
5. **Thigh.** Bolt both RS03 housings (hip pitch LL3, knee LL4) to L03 with 16 M4 flat heads. Join L03 and
   L04 on four 60 mm standoffs. The knee output drives L05 and the shin's top, the knee idler axle threads
   into L04.
6. **Hip.** Bolt the RS03 hip roll (LL2) into the L01 ring. Fit L02 (hip yoke) to the hip roll output with
   dowels and 6 M4 socket heads through its wall. Hang the thigh in the yoke: the hip pitch output drives
   L05 and the yoke's drive arm, the 626 in the idler arm rides an M6 axle threaded into L04.
7. **Zero.** For each joint, slide a 4 mm pin through its zero holes (hip yaw, hip pitch, knee, ankle
   pitch, ankle roll), then run `sysid.bench zero` for that actuator. Hip roll is zeroed with the printed
   gauge X06 standing on the yoke wall. `cad.check` proves every zero-pin path is open in the CAD.
   `zero` also switches the actuator to report positions in -pi to pi and saves both. The factory setting
   reports 0 to 2 pi, so a joint resting at -0.2 rad would read 6.1 and the robot would refuse to stand.
   Power-cycle afterwards and check that `status` shows every joint near zero.
8. Move every joint by hand through its range. Nothing may pull a cable or touch.

### Pelvis and torso (P02, P04, T01 to T06)

![Torso](img/torso.png)

1. Bolt both RS02 hip yaw housings (LL1, RL1) up under the pelvis plate P02, 9 M3 flat heads each.
2. Hang each leg: the L01 bracket bolts up to the hip yaw output with dowels and 6 M4 socket heads.
3. Fix the IMU board on its standoffs at the pelvis centre, X along the robot's forward direction.
4. Stand the two side pans (T01) on P02 with M4 button heads into the plate's tapped holes.
5. Build the trays on the bench, then slide each in from the front and bolt it to the side pans:
   battery tray (packs strapped on edge, fuse, resistor), power tray (power board on nylon standoffs, CAN hub,
   12 V converter), compute tray (mini PC, USB hub, RC receiver and relay, servo adapter).
6. Bolt the shoulder doubler (T03) and RS02 shoulder pitch housing to each side pan from inside.
7. Fit the back panel T06 with its e-stop, XT90-S key socket and antenna grommet, then the top plate T02
   with the neck pan servo hanging under it and the two M8 eye bolts through it.

### Arm (A01 to A11) and gripper, twice

![Arm](img/arm.png)

1. Print the SO-101 follower gripper body and moving jaw, and assemble them on their STS3215 as the
   SO-ARM100 instructions describe. Fit the wrist camera mount and camera.
2. Bolt the gripper's horn side to A07 (four M3, its holes sit 15 degrees off the six M4 holes on purpose),
   and A07 to the wrist roll EL05 output.
3. Hang the wrist roll EL05 under the forearm shelf (A05) on its 4 rear M3 screws.
4. The elbow RS00 bolts to A03. A11 and the forearm bolt to its output.
5. The arm yaw EL05 hangs under the A02 shelf on its rear screws. A03 bolts to its output.
6. A02 bolts to the shoulder roll RS02 output, the RS02 housing sits in the A01 ring.
7. Fit A01 to the shoulder pitch output first (flat heads, no dowels on this joint), then the roll housing.
8. **Zero.** The arms have no zero pins. With the robot hanging in the harness and the arm hanging free,
   use a digital angle gauge on flat faces: shoulder pitch when A01's side plate reads vertical, shoulder
   roll when A02's plate reads vertical, elbow when the forearm (A05) reads vertical, arm yaw when A03's
   side plate is parallel to the torso side pan (equal caliper readings front and back), wrist roll when
   the gripper's fixed jaw faces forward. Run `sysid.bench zero` at each, then power-cycle.

### Head (H01, H02)

![Head](img/head.png)

The pan servo hangs under the top plate. The cradle H01 bolts to its horn and holds the tilt servo by its
sides. The head shell H02 is a yoke on the tilt servo's two horns, with the RealSense on the upper rib and
the stereo camera board on the lower one, its lenses at the two 16 mm holes.

## 7. Wiring

![Wiring](img/wiring.svg)

- RobStride actuators have one connector set each and nothing passes through them, so each limb is a trunk
  with a tap at every actuator. Cut list, plugs and splices: `docs/harness.md`. The RS02, RS06, RS00 and EL05
  take an XT30(2+2). The RS03 takes an XT30 for power and a separate GH1.25 2-pin plug for CAN. The last tap
  of each limb carries a 120 ohm resistor across CAN H and L.
- Set the 120 ohm DIP switch on for every CAN hub channel and on the power board.
- The emergency stop's NO contact goes to the power board's e-stop terminal. Its NC contact goes to the IMU
  bridge (GPIO 4 and GND).
- The RC relay's COM and NO go in parallel with the e-stop's NO contact. In the transmitter, set the
  receiver's failsafe for channel 5 to the stop position, so losing the transmitter closes the relay and
  cuts motor power in hardware. Channel 5's signal also goes to the IMU bridge (GPIO 5), and the robot counts
  as stopped unless that signal says run. So a transmitter that is off, unbound or out of range, or a
  receiver without power, also stops it, in software.
- Power the RC receiver and the USB hub from the power board's 5 V output, the servo bus from its 12 V
  output, and the 24 to 12 V converter (for the computer) from its 24 V output.
- Label both ends of every cable with its joint code.
- Batteries charge outside the robot, in the LiPo bag, never unattended.

## 8. Commissioning

Each step names the command that does it and what must be true before moving on. Software setup is in
`docs/software.md`.

| Step | What | Command | Pass when |
|---|---|---|---|
| C1 | Power board on the bench supply, resistor fitted, e-stop and RC relay wired | `sysid.bench power-setup --channel can4 --full-charge 48` | The board says it is ready with the transmitter off and with it on. The e-stop, the transmitter's stop switch, and switching the transmitter off each cut the branch outputs |
| C2 | Power board telemetry | `sysid.bench power-status --channel can4` | Battery volts within 0.5 V of a multimeter |
| C3 | Each actuator, alone on the bench: ID, firmware, position range | `sysid.bench scan`, `set-id --from 127 --to <ID>`, `zero`, power-cycle | It answers on its joint's ID (`docs/img/wiring.svg` lists them). All units of a model run the same firmware. After the power-cycle it reports a position between -pi and pi |
| C4 | Each bench-kit actuator on X01 | `sysid.bench step`, `sweep`, `hold --torque <rated>`, then `sysid.fit` | Fit residual under 10% of rated torque. Under 110 C after 10 minutes at rated torque. Bus stays under 56.4 V when the loaded bar is dropped and caught |
| C5 | Servos | Feetech's tool, then fill `zero_counts` in `config/robot.yaml` | Each servo reads its zero with its joint at zero |
| C6 | IMU bridge | flash `lowlevel/firmware/imu_bridge`, run the daemon with `--harness` and tilt the robot by hand | `status` tilt follows the robot. `emergency_stop` is true while the button is pressed, while the transmitter is off or switched to stop, and false only with the transmitter on and at run |
| C7 | One leg on the stand | zero every joint (section 6), daemon `--harness`, `stand` | Each joint moves the way the simulation does. Squat torques within 20% of `tools.torque_check` |
| C8 | Lower body on the harness | daemon `--real`, harness slack, `stand`, then `walk` | Stands 60 s. Walks 5 m ten times with the harness slack. E-stop and RC switch both drop it into damping |
| C9 | Whole robot | MCP server, Claude | "Bring me the bottle" from 3 m succeeds 7 times in 10 |

The robot comes alive only by hand: the daemon never starts at boot.

## 9. Gates

Spend on the next order only after the gate before it passes.

- **Bench gate (C1 to C4):** the simulated actuator matches the bench step response within 10%, no
  overheating after 10 minutes at rated torque, and the regen clamp holds. Then place order 2.
- **Lower-body gate (C5 to C8):** walks 5 m ten times in a row on the harness. Then place order 3.
- **Whole-robot gate (C9):** the plan's goal.

## 10. Harness gantry

A frame that catches the robot when it falls. Two A-frame legs of 2x4 lumber 1.9 m tall, 1.2 m apart at the
base, joined at the top by a 1.5 m 2x4 beam with a single-sheave pulley in the middle. A rope runs from a
cleat on one leg over the pulley to a 400 mm spreader bar, whose two ends clip to the robot's eye bolts.
For walking tests, lower the rope until the robot carries its own weight with 50 mm of slack.

## 11. Battery rules

- Two 6S packs in series: 50.4 V full, 44.4 V nominal. The robot refuses to stand below 43.2 V and drops
  to damping below 40.8 V.
- Charge each pack on its own channel, in the LiPo bag, on a non-flammable surface, attended.
- Store at 3.8 V per cell. Retire a pack that is puffed, dented, or was in a hard fall.
- Unplug the XT90-S key whenever nobody is next to the robot.
