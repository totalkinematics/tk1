# Build package

This tab holds what is needed to order, make and assemble the robot. The reasoning behind each choice is in the plan tab.

## Kickoff checklist

Nothing can print yet, because no part has been modeled. The first printable parts are the three bench-stand pieces, and modeling them is the first CAD task.

- [ ] Read the label on the Jetson to see whether it is an Orin Nano or the original Nano.
- [ ] Confirm a workspace that allows 48 V bench work, and ask about LiPo batteries and a harness frame for later.
- [ ] Confirm which materials free printing covers (PETG, carbon-filled nylon) and any print-hour limit.
- [ ] Open an Onshape education account and create the document "Humanoid v1".
- [ ] Download RobStride's STEP models for the 00, 02, 03, 06 and EduLite 05 from its GitHub and import them into Onshape.
- [ ] Fork the Berkeley Humanoid Lite repository and create the folder layout from the plan tab.
- [ ] Request GPU time on Purdue's research cluster, or open a GPU rental account.
- [ ] Email RobStride for a quote on all 24 actuators: price, lead time, shipping to Indiana, education discount.
- [ ] Place Order 1, the bench kit.
- [ ] Model the bench stand (parts X01 to X03), print it, and have the aluminum plate cut.
- [ ] Start Phase 0: build the simplified robot model and train the first walking policy.

## Purchase orders

Four orders total $7,935, and each one is placed only after the previous phase passes its gate. RobStride prices are from RCDrone's listing on 16 November 2026. All other prices are approximate and need checking when ordering.

### Order 1: bench kit, place now ($890)

| Item | Vendor | Qty | Cost (USD) |
|---|---|---|---|
| RobStride 03 actuator | RCDrone or RobStride direct | 1 | 224 |
| RobStride 02 actuator | RCDrone or RobStride direct | 1 | 189 |
| RobStride USB-CAN-HUB | RCDrone | 1 | 91 |
| RobStride Power Board | RCDrone | 1 | 178 |
| RobStride Bleeder Module | RCDrone | 1 | 48 |
| Mean Well LRS-600-48 power supply with AC cord | Digi-Key, Mouser or Amazon | 1 | 80 |
| 12 and 16 AWG silicone wire, XT60 and XT90 connectors, twisted pair, ferrules | Amazon | 1 set | 80 |

Also buy these now. They are budgeted in later orders, so the total does not change: the anti-spark switch and emergency-stop button ($80), a scale ($15), an M3, M4 and M5 screw assortment with heat-set inserts ($60), and a 6 mm 6061 plate, 250 by 250 mm, from SendCutSend with a 500 mm aluminum flat bar ($50) for the bench stand.

### Order 2: first leg prototype, after the Phase 1 gate ($1,070)

| Item | Vendor | Qty | Cost (USD) |
|---|---|---|---|
| RobStride 03 actuator | RCDrone or RobStride direct | 1 | 224 |
| RobStride 06 actuator | RCDrone or RobStride direct | 2 | 478 |
| RobStride 00 actuator | RCDrone or RobStride direct | 1 | 159 |
| Carbon tube, 30 mm outer diameter, 2 mm wall, 500 mm | Amazon or AliExpress | 1 | 40 |
| 6061-T6 actuator mount plates, laser cut | SendCutSend | 1 set | 90 |
| Bearings, screws, inserts | McMaster-Carr or Amazon | 1 set | 79 |

### Order 3: lower body, after the Phase 2 gate ($3,350)

| Item | Vendor | Qty | Cost (USD) |
|---|---|---|---|
| RobStride 03 actuator | RCDrone or RobStride direct | 2 | 448 |
| RobStride 06 actuator | RCDrone or RobStride direct | 2 | 478 |
| RobStride 02 actuator | RCDrone or RobStride direct | 1 | 189 |
| RobStride 00 actuator | RCDrone or RobStride direct | 1 | 159 |
| Spare RobStride 03 and RobStride 02 | RCDrone or RobStride direct | 2 | 413 |
| Machined leg and pelvis brackets, 6061-T6, about 14 unique parts in mirrored pairs | JLCCNC or PCBWay | 1 set | 560 |
| Pelvis frame, 5052 sheet, cut and bent | SendCutSend | 1 | 90 |
| Carbon tubes for both legs, with 3M DP420 epoxy | Rock West Composites or DragonPlate | 1 set | 150 |
| Bearings, screws, threadlocker | McMaster-Carr or Misumi | 1 set | 118 |
| Two 6S 5000 mAh LiPo packs, balance charger, LiPo bag | CNHL, ToolkitRC | 1 set | 225 |
| Power cutoff: anti-spark switch, stop button, wireless relay, 60 A fuse and holder | Flipsky, Amazon | 1 set | 95 |
| Intel N100 mini PC | Beelink | 1 | 180 |
| Adafruit BNO085 IMU | Adafruit | 1 | 30 |
| Harness frame and remaining test equipment | Hardware store | 1 set | 215 |

### Order 4: upper body, after the Phase 3 gate ($2,625)

| Item | Vendor | Qty | Cost (USD) |
|---|---|---|---|
| RobStride 02 actuator | RCDrone or RobStride direct | 4 | 756 |
| RobStride 00 actuator | RCDrone or RobStride direct | 2 | 318 |
| RobStride EduLite 05 actuator | RCDrone or RobStride direct | 4 | 388 |
| Feetech STS3215 servos with bus adapter | Feetech or Amazon | 4 | 100 |
| Intel RealSense D435i | RealSense store or Amazon | 1 | 330 |
| Wide-angle 1080p USB camera modules | Amazon | 2 | 50 |
| USB speakerphone | Amazon | 1 | 50 |
| Machined shoulder brackets, 6061-T6 | JLCCNC or PCBWay | 1 set | 240 |
| Torso frame, 5052 sheet, cut and bent | SendCutSend | 1 | 110 |
| Carbon tubes, 20 mm, for both arms | Rock West Composites or DragonPlate | 1 set | 85 |
| MJF nylon PA12 parts: head, covers, gripper fingers, cable guides | JLC3DP | 1 set | 150 |
| Screws and bearings | McMaster-Carr | 1 set | 48 |

Three notes on ordering:

- The powered USB hub ($25) and the IMU bridge board ($8) come out of contingency.
- Expect roughly 1 to 3 weeks for actuators shipped from China, 1 to 2 weeks for machined parts and about a week for laser-cut sheet. These are estimates, so get real lead times with each quote.
- Get RobStride's direct quote before Order 2. Buying the remaining 22 actuators in one or two shipments may cut both price and shipping.

## Custom parts manifest

The robot needs about 45 unique custom parts. Each ID below is also the name of its CadQuery script, STEP file, print job and machining order line. Dimensions and bolt patterns are set in CAD from RobStride's STEP models, so none are listed here. Quantities are for the whole robot.

### Test equipment

| ID | Part | Qty | Made from |
|---|---|---|---|
| X01 | Bench mount plate, holds one actuator and carries its heat | 1 | 6 mm 6061, laser cut |
| X02 | Lever arm adapter, output flange to flat bar | 1 | Carbon-filled nylon print |
| X03 | Bench stand feet | 2 | PETG print |
| X04 | Leg test stand bracket, clamps the hip to a post | 1 | PETG print |
| X05 | Tube bonding jig | 2 | PETG print |
| X06 | Zeroing jig, one per joint type | 6 | PETG print |

### Legs

| ID | Part | Qty | Prototype | Final |
|---|---|---|---|---|
| L01 | Hip yaw output bracket, carries the hip roll actuator | 2 | Nylon print | Machined 6061 |
| L02 | Hip roll clevis, carries the hip pitch actuator | 2 | Nylon print | Machined 6061 |
| L03 | Thigh upper fitting, hip pitch output to thigh tube | 2 | Nylon print | Machined 6061 |
| L04 | Hip pitch support arm with bearing | 2 | Nylon print | Machined 6061 |
| L05 | Knee housing, thigh tube to knee actuator | 2 | Nylon print | Machined 6061 |
| L06 | Shin upper fitting, knee output to shin tube | 2 | Nylon print | Machined 6061 |
| L07 | Knee support plate with bearing | 2 | Nylon print | Machined 6061 |
| L08 | Ankle housing, shin tube to ankle pitch actuator | 2 | Nylon print | Machined 6061 |
| L09 | Ankle cross bracket, carries the ankle roll actuator | 2 | Nylon print | Machined 6061 |
| L10 | Ankle pitch support plate with bearing | 2 | Nylon print | Machined 6061 |
| L11 | Foot plate | 2 | PETG print | 5 mm 6061, laser cut |
| L12 | Sole | 2 | TPU print | 3 mm rubber sheet |
| L13 | Thigh tube, 30 mm | 2 | Budget carbon tube | Rock West carbon tube, bonded |
| L14 | Shin tube, 30 mm | 2 | Budget carbon tube | Rock West carbon tube, bonded |
| L15 | Cable clips and guides | 20 | PETG print | MJF nylon |

### Pelvis and torso

| ID | Part | Qty | Prototype | Final |
|---|---|---|---|---|
| P01 | Pelvis frame | 1 | PETG print | 2.5 mm 5052 sheet, bent |
| P02 | Hip yaw mount plate | 2 | Laser-cut 6061 | Machined 6061 |
| P03 | IMU mount | 1 | PETG print | MJF nylon |
| P04 | Battery tray with strap slots | 1 | PETG print | 5052 sheet, bent |
| T01 | Torso frame | 1 | PETG print | 2 mm 5052 sheet, bent |
| T02 | Electronics tray: power board, bleeder, CAN hub, computer | 1 | PETG print | 5052 sheet |
| T03 | Shoulder mount plate | 2 | Laser-cut 6061 | Machined 6061 |
| T04 | Neck mount | 1 | PETG print | MJF nylon |
| T05 | Rear panel: stop button, power switch, charge port | 1 | PETG print | 5052 sheet |
| T06 | Front and back covers | 2 | PETG print | MJF nylon |

### Arms and head

| ID | Part | Qty | Prototype | Final |
|---|---|---|---|---|
| A01 | Shoulder bracket, carries the shoulder roll actuator | 2 | Nylon print | Machined 6061 |
| A02 | Upper-arm fitting, carries the yaw actuator | 2 | Nylon print | Machined 6061 |
| A03 | Upper-arm tube, 20 mm | 2 | Budget carbon tube | Rock West carbon tube, bonded |
| A04 | Elbow housing | 2 | Nylon print | MJF nylon on an aluminum plate |
| A05 | Forearm fitting with 20 mm tube | 2 | Nylon print | MJF nylon, bonded tube |
| A06 | Wrist housing | 2 | PETG print | MJF nylon on an aluminum plate |
| A07 | Gripper body | 2 | PETG print | MJF nylon |
| A08 | Gripper fingers with rubber pads | 4 | PETG print | MJF nylon |
| A09 | Wrist camera mount | 2 | PETG print | MJF nylon |
| H01 | Neck pan and tilt bracket | 1 | PETG print | MJF nylon |
| H02 | Head shell with depth camera mount | 1 | PETG print | MJF nylon |
| H03 | Speakerphone mount, in the torso | 1 | PETG print | MJF nylon |

Left and right parts are mirrored from one script, so each machined part is ordered as a pair.

## Hardware standards

One set of rules for every part keeps the robot serviceable with four hex drivers.

### Fasteners

- Alloy steel socket head cap screws, class 12.9, in M3, M4 and M5 only. The screws that go into each actuator follow its STEP model and manual.
- Threads cut in aluminum engage at least 1.5 times the screw diameter.
- Printed and MJF parts use brass heat-set inserts or through-bolts with locknuts.
- Loctite 243 goes on every screw into metal, and each torqued screw gets a paint-pen mark.
- Starting torque values for steel screws in aluminum threads: 1.2 N·m for M3, 2.8 N·m for M4 and 5.5 N·m for M5. These are typical figures, and the RobStride manual's values take priority for actuator screws.

### Materials and machining notes

- **Machined parts:** 6061-T6, general tolerance 0.1 mm, bearing bores to H7, edges broken, bead blasted. Anodizing is optional.
- **Sheet parts:** 5052-H32, 2.5 mm for the pelvis and 2 mm for the torso, with bend radii from SendCutSend's guidelines.
- **MJF parts:** PA12 nylon with walls of at least 1.5 mm.
- **Bearings:** thin-section deep-groove ball bearings, pressed into aluminum bores. Sizes are chosen in CAD.

### Bonded tubes

1. Sand the bond area on the tube and the fitting, then clean both with isopropyl alcohol.
2. Apply 3M DP420 and assemble in the bonding jig (X05) so both end fittings stay parallel.
3. Cure for 24 hours before any load.
4. Add one M4 cross-bolt through each bonded joint as a mechanical backup.

### Joint codes and CAN addresses

Every actuator, cable and config entry uses the same code. Label both ends of every cable.

| Limb | CAN bus | Joints in order | Codes | CAN IDs |
|---|---|---|---|---|
| Left leg | 1 | Hip yaw, hip roll, hip pitch, knee, ankle pitch, ankle roll | LL1 to LL6 | 11 to 16 |
| Right leg | 2 | Hip yaw, hip roll, hip pitch, knee, ankle pitch, ankle roll | RL1 to RL6 | 21 to 26 |
| Left arm | 3 | Shoulder pitch, shoulder roll, upper-arm yaw, elbow, wrist roll | LA1 to LA5 | 31 to 35 |
| Right arm | 4 | Shoulder pitch, shoulder roll, upper-arm yaw, elbow, wrist roll | RA1 to RA5 | 41 to 45 |

## Assembly procedures

Every joint is built the same way, and each body part is built from the far end inward so cables can be routed as it grows.

### Any joint module

1. Commission the actuator on the bench first: CAN ID, firmware check, direction. Steps are in the next section.
2. Dry-fit the actuator in its bracket and check where the cable exits.
3. Apply threadlocker and tighten the body screws in a star pattern to the torque in the standards.
4. Press the support bearing into its bore and fit its shaft or shoulder bolt.
5. Bolt the output flange to the next link with the joint held in its zeroing jig (X06).
6. Route the cable with a service loop and clip it within 30 mm of the connector.
7. Move the joint by hand through its full range. Nothing may pull on a cable or collide. Record the measured range.
8. Weigh the finished module and log it in the mass table.

### Leg, from foot to hip

1. Foot plate and sole onto the ankle roll actuator (L11, L12).
2. Ankle cross bracket and ankle pitch actuator into the ankle housing (L09, L10, L08).
3. Bond the shin tube into the ankle housing and shin upper fitting in the jig (L14, L06). Cure 24 hours.
4. Knee actuator into the knee housing, then join it to the shin upper fitting with the knee support plate (L05, L07).
5. Bond the thigh tube into the knee housing and thigh upper fitting (L13, L03). Cure 24 hours.
6. Hip pitch actuator into the hip roll clevis, joined to the thigh with the support arm (L02, L04).
7. Hip roll actuator onto the hip yaw output bracket (L01).
8. Daisy-chain CAN and power down the leg, label both ends of each cable, and test all six joints from the bench supply.

### Pelvis and lower body

1. Bolt the hip yaw actuators to the pelvis frame through their mount plates (P01, P02).
2. Hang each leg from its hip yaw output.
3. Fix the IMU mount and IMU inside the pelvis (P03).
4. Fit the battery tray low and centered (P04).
5. Connect both leg buses to the CAN hub and both power branches to the power board.

### Torso, arms and head

1. Build the electronics tray on the bench: power board, bleeder, CAN hub, computer, USB hub (T02).
2. Mount the fuse, power switch, stop button and charge port on the rear panel, reachable without removing a cover (T05).
3. Bolt the torso frame to the pelvis and slide in the tray (T01).
4. Build each arm from the gripper inward: gripper, wrist, forearm, elbow, upper arm, shoulder (A07 to A01).
5. Hang each arm from its shoulder mount plate and connect its bus (T03).
6. Fit the neck, head and depth camera, then the speakerphone (T04, H01 to H03).
7. Fit covers last, after the first walking tests (T06).

### Before the first standing test

- [ ] Robot hangs from the harness with its feet off the floor.
- [ ] Every structural screw carries a paint mark.
- [ ] Every joint's measured range is entered as its software limit.
- [ ] The emergency stop cuts actuator power when pressed, and so does the wireless remote.
- [ ] The safety supervisor is running with torque and temperature limits loaded.

## Commissioning

Every actuator is set up alone on the bench before it goes into the robot, and the assembled robot is powered up in stages with its feet off the floor.

### Each actuator, before installation

1. Connect the actuator alone to the bench supply through the power board, with the bleeder on the bus and the CAN hub attached.
2. In RobStride's MotorStudio, set its CAN ID from the joint code table and write the code on the housing.
3. Record its firmware version. All actuators of one model should match.
4. Confirm that a positive command turns the output the way the robot model expects, and record the sign in the driver config.
5. Set position, speed and torque limits in the driver config.
6. Run the step and sweep tests from the system identification scripts and save the log.
7. Hold rated torque for 10 minutes on the aluminum bench plate and record the temperature rise.

### First power-on of the lower body

1. Hang the robot on the harness, feet clear of the floor, and power it from the bench supply, not the battery.
2. Start the safety supervisor, then switch all joints to damping mode. Move each leg by hand and watch the logged angles.
3. Drive one joint at a time through a slow, small back-and-forth motion.
4. Run the standing policy with the harness taut, then lower the robot until its feet carry weight.
5. Repeat on battery power only after two clean sessions on the bench supply.

### Battery rules

- Charge inside the LiPo bag, on a non-flammable surface, and never unattended.
- Stop at 42 V under load, which is 3.5 V per cell. The cell alarm on the balance leads is the backup.
- Store packs at 3.8 V per cell if they will sit for more than a few days.
- Retire any pack that is puffed, dented or was in a hard fall.

## Tools and consumables

Most of this is standard makerspace equipment. The torque screwdriver and the epoxy applicator are the two items worth buying if the space lacks them.

| Group | Items |
|---|---|
| Hand tools | Hex drivers in 2, 2.5, 3 and 4 mm, torque screwdriver covering 0.5 to 6 N·m, calipers, deburring tool, flush cutters |
| Pressing and fitting | Arbor press or bench vise with soft jaws for bearings, rubber mallet |
| Electrical | Soldering iron with a heat-set insert tip, ferrule crimper, wire strippers, heat gun, multimeter |
| Measuring | Scale reading to 1 g, infrared thermometer |
| Bonding | 3M DP420, applicator gun, mixing nozzles, 120-grit sandpaper, isopropyl alcohol, gloves |
| Consumables | Loctite 243, paint pen, cable ties, adhesive cable clips, braided sleeve, heat-shrink tubing, cable labels |
| Safety | Safety glasses, LiPo bag, ABC fire extinguisher within reach of the bench |
