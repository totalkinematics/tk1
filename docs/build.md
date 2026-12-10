# tk1 build guide

From ordering parts to a robot that stands, walks and picks things up. Read `docs/plan.md` first for why
the robot is built this way. Every number below comes from the spec or the CAD, and the generated files
it points to (`cad/out`, `docs/bom.md`, `docs/harness.md`, `docs/img/wiring.svg`, `docs/fixtures.md`) are rebuilt by the commands in section 1.

![tk1](img/robot.png)

## 1. Regenerate the build files

Run these on any computer with `uv` installed, before every order, so the files match the code you have.

```sh
uv sync --extra cad
uv run python -m tools.fetch_vendor          # RobStride and SO-101 models, checked by SHA-256
uv run python -m cad.export --files          # STEP, DXF, drawings, parts/fastener/component lists
uv run python -m cad.check                   # clash sweep and bolt-hole probes. Must print 0 problem(s)
uv run python -m tools.bom                   # docs/bom.md and bom/bom.csv
uv run python -m tools.fixtures              # docs/fixtures.md and docs/img/fixtures.png
uv run python -m tools.harness               # docs/harness.md
uv run python -m tools.wiring                # docs/img/wiring.svg
uv run python -m tools.fixtures              # docs/fixtures.md
uv run python -m tools.arm_poses             # assets/arm_poses.json
uv run python -m tools.renders               # docs/img/*.png and docs/img/renders.json
TK1_REQUIRE_CAD=1 uv run pytest              # every check in the repo; stops if the cad extra is missing
```

What the build assumes is in reach, stated once: a makerspace or shop with a drill press (the stand's M8
countersinks) and an FDM printer that prints PA6-CF from a filament dryer (X02, X10, X11; without one, order them in
MJF PA12 like H01), a bench that can be screwed into, a 115 V outlet beside it, and for the mini PC's first evening (Ubuntu and its BIOS setting) a monitor with an HDMI cable and a USB keyboard.

`cad/out/parts.csv` lists every custom part with its material, process, quantity, size, mass, notes and
files. `cad/out/fasteners.csv` totals every screw, dowel and nut. `cad/out/drawings/<ID>.png` shows each
part from four sides.

## 2. Orders

Four orders, each placed only after the previous phase passes its gate (section 9). The top half comes first, so
the robot works on its stand long before it walks. Prices, links and which prices are estimates are in
`docs/bom.md`.

| Order | When | What | Cost |
|---|---|---|---|
| 1 | Now | Bench kit: one RS02, one RS00 and one EL05 (each goes into an arm afterwards; C3 checks all three models before order 2), the legs' spare RS03 (C3 on arrival, C4 before order 4), CAN hub, power board, the dump resistor and its 3 A fuse, the C1 0x8001 branch-load kit, bench supply and the tether lead that later runs the top half from it, the XT90-S key and 50 A fuse lead (the bench main switch), a 2NC e-stop in a 22 mm box, RC radio and relay, wiring, bench fixtures and their screws, the proof-load lever X14 and its spacers X15 and X16, tools, meters, hand tools and consumables. The IMU and its two ESP32-C3 bridge boards, proved on the bench before the torso parts are cut. A travel router for the robot's network. The mini PC: the bench tools need Linux for SocketCAN, and it moves into the torso later. The stand: plates S01 and S02, column, brackets and the plywood base board, so it is ready before the torso parts arrive | about $3,280 |
| 2 | Bench gate passed | The top half: torso parts, batteries, the other arm actuators, arm and head parts with the phone frame, cameras, servos, grippers, the USB hub's own 5 V converter, the torso wiring line, the workshop hoist, the gate props, the RS00 bench adapter. One of the legs' two RS06 with its bench adapter (ring X07, spacer X10) and one more L03 and L08 plate, the left-hand L03_L and L08_L, so C4b measures both leg models' heat on their own plates before order 4 | about $3,510 |
| 3 | Not planned: optional, any time after the top-half gate | The wheeled base: chassis, two RS00, wheels, tyres, casters | about $740 |
| 4 | Top-half gate passed | The legs: 12 actuators (six RS03, three RS02 with that model's spare, two RS00 and one RS06; the spare RS03 came in order 1 and the other RS06 in order 2), leg parts, pelvis plate, bearings | about $3,170 |

The planned build, without the wheeled base, is $9,966 at sellers' prices. With the optional wheeled base, $10,703.

Those are sellers' prices. What lands at the door is more, and `tools.bom` prints it: each order with import duty by
seller, one shipping charge for each cart, and 7% sales tax. **The planned build lands at about $11,098 before tax,
$11,875 with tax, and $13,657 with 15% contingency on top: that last figure is the cash to set aside.** The table is
at the top of `docs/bom.md`. Order 1 alone lands at about $3,531, $3,779 with tax.

How far to trust it: the duty rates, the shipping charges and the tax rate are stated estimates in the `landed` block
of `bom/items.yaml`, none read at a checkout. China-shipped goods pay about 41.5% (actuators, electronics) to 77.5%
(machined aluminium, steel), the sourcing study's rates of 18 November, since de minimis no longer applies to China;
Amazon, US-warehouse and duty-paid sellers carry no duty. $4,604 of the planned build's sellers' prices ($5,081 with
the optional wheeled base) are themselves estimates, and custom-part prices are good to about 40% until the files are
quoted: that alone can use $500 of the
contingency. The round-3 review, working from the sourcing study's own dearer prices for fasteners, wiring and custom
parts, put the cash needed at $13,500 to $13,800. Treat $13,657 as the low end of the range and that as the high end
until order 1's real carts say which. Reaming the IT7 (H7 and round F7) holes ourselves (section 3) is already in these
prices; it saves about $700 over the vendors that quote IT7.

Buy every RobStride actuator from RobStride's own Amazon store (RobstrideDynamics): shipped by Amazon, duty paid,
2 to 5 days, up to 30 per order. Before order 4, check that six RS03s can ship at once.

Email RobStride the day order 1 is placed: the email goes with order 1, so the answers are in hand before order 2 buys
the other seven arm actuators and before C1 has to find the power board's answers the slow way. One email, these
questions:

- Bearings. The output bearing's moment rating for all five models (RS03, RS06, RS02, RS00, EL05), and the RS00's
  radial and tilting load rating: it carries the foot at ankle roll and a wheel on the wheeled base.
- Torque. The EL05's torque scale (its manual says 6 N·m in the frame text and 5.5 in the sample code). Rated and peak
  torque with the T-N curve and the stall table for the RS02, RS06, RS00 and EL05, as the RS03's manual gives them.
  Backlash and torsional stiffness of all five models. The delay from a CAN command to torque at the output.
- Housing. Whether an actuator's housing is connected to its supply negative inside (section 7, grounds).
- Power board. Whether an e-stop that is already pressed at power-up latches the outputs off. Whether parameter writes
  (0x6004, 0x8001, 0x8003) take effect at once or only after a power cycle, and whether they survive one. Whether the regen
  dump needs the 12 V output switched on. What bit 22 of the status word reports. The byte order of the voltages in
  the status frame, and what its current field measures, in what unit and at what scale. And the V1.5 board manual
  as a file: section 12 and C1 rest on it, and only V1.3 is in `cad/vendor`.
- A quote on the leg actuators. A quote beats Amazon only below about $160 per RS03 and $105 per RS02, so the email
  is mostly for the answers.

If the reply never comes, the bench answers what it can: C1 and C2 for the power board, C4a's proof-load for the RS03
and RS02 bearings, C7b for the EL05's scale.

### Placing order 1

Order 1 is 18 carts with lead times from the same day to 6 weeks, and Amazon's 30-day return window starts when a
part arrives. `docs/bom.md` lists every cart with its lines under "Order 1 carts", generated from `bom/items.yaml`;
the table below is the same sellers in the sequence to place them, so the bench actuators arrive after the parts
that power and talk to them. Nothing in order 1 is optional for C1 to C4 except what the lines say to skip if owned.

| When | Seller | What | Why then |
|---|---|---|---|
| Day 0, first | DigiKey | The e-stop: the IDEC from whichever seller a browser shows in stock, else the Schneider XB5AS8444. In the same cart the dump resistor (Ohmite HS100 10R J), the C1 0x8001 branch-load kit (two HS100 8R2 J resistors and >= 60 V DC, >= 15 A manual switch/breaker), the 58 V MAXI and MINI fuses, and the power board's output leads (Micro-Fit 3.0, the board-plugs line) | DigiKey showed no e-stop in stock and 6 weeks. The power board will not power on without the resistor, C1 stage 2 wires the CAN hub's ground to the board's 5 V output through the Micro-Fit pigtail (and uses the branch-load kit if proving 0x8001 act-timing), and C1 stage 3 wires the stop chain to that 5 V output, so C1 waits on this cart |
| Day 0 | RCDrone | The power board and the CAN hub. Their mating leads are bought elsewhere: Micro-Fit 3.0 for the board's outputs (DigiKey), a GH1.25 2-pin lead for its CAN LINK and a USB-C data cable for the hub (the wiring kit) | 10 to 25 days from Shenzhen, the slowest cart |
| Day 0 | Flyingtech | The RC relay | From the UK, 1 to 2 weeks; C1 stage 3 waits on it |
| Day 0 | ATC Semitec | The ST-22 thermal cutoffs, a pack of ten | From the UK, about a week |
| Day 0 | Mouser | Ten 3 A dump fuses, five 2 A to step down to, and their Littelfuse 0FHM0002ZXJ MINI holder, and a second holder for the tether if Amazon's is not that part; the mains kit's Schurter DD11.0111.1111 inlet, mandatory separate Schurter 4301.1405 1-pole Fusedrawer 2 (or 4301.1407 Extra-Safe; DD11 ships without a drawer) and fuses from Mouser (its cord, wire, M3.5 (#6) fork terminals and two PG7 glands ride in the Amazon cart) | 2 to 4 days |
| Day 0 | Jameco | The bench supply | About a week |
| Day 0 | SendCutSend | X01, X09, X14, X15, X16, S01, S02, with the settings in section 3 | About a week, plus 1 to 2 days each for countersinking, tapping and hardware |
| Day 0 | Misumi | The column, by the part number `docs/bom.md` prints (HFS8-4040, S01's cut length in mm, HPW), and the four corner brackets | Before paying, check that the configurator shows HPW as M8 depth 15 with a helical insert: the screws are sized for it, and a cut length is not returnable |
| Day 0 | McMaster-Carr | One pack of each fastener size with a count in `fasteners.csv`'s `order_1` column, skipping rows already supplied by Misumi (`HBLFSSW8-SET`) or installed by SendCutSend (`PEM S-M4-0`) | 1 to 2 days |
| Day 0 | Amazon | The mini PC, the wiring kit, the tether, the XT90-S key and fuse lead, two stop delay relays (FRM01, 5 V), the e-stop box, the ESP32 boards, the bridge bench hookup, the meters, the consumables and the hand tools | 2 to 5 days. Nothing waits on them, and the PC's checks fill the wait |
| Day 0 | Walmart, Adafruit, GL.iNet | The radio and receiver; the IMU; the router | 2 to 7 days |
| Day 0 | any tool seller | The tools line, less what the makerspace has. The 4 F7 (4.015 mm) and 3 F7 (3.01 mm) chucking reamers are needed for order 2 (A02, A11) and can wait until then; the 19 H7 and 4 H7 reamers can wait for order 4 (no order-1 or order-2 part has an H7 hole) | The countersink bit is needed when the plates land |
| Day 0 | hardware store, Home Depot | The lever bar (a 36 in length: its offcut is C3's gauge bar), 16.3 kg of weight plates, the M8 rod, nuts and fender washers that clamp them to X14, the hold-down board, hooks and foam block; at Home Depot the stand's 2 x 2 ft 23/32 in plywood base board | Same day; the stand is not stood up without the board |
| Day 0 | makerspace | The prints: X02, X03 and X11 now; X13 once the bench supply has arrived and its trimmer and LED have been measured against the cover's two holes (section 5); a trial T07 once the BNO085 has arrived, for C3b's fit check | A few evenings; X02 in PA6-CF |
| When RCDrone's tracking shows the hub in the country, or on day 0 | Amazon (RobstrideDynamics) | The RS02, RS00, EL05 and the spare RS03 | 2 to 5 days; their 30-day windows then cover C1, C3 and C4. Read the return date printed on each listing first: Amazon's holiday rule has made purchases from 1 November to 31 December returnable until 31 January (a secondary report of its October 2026 notice, not read on Amazon). If the listing says 31 January, order all four on day 0: the one stock-out seen so far was at this seller |

Arrival checks, inside each seller's return window:

- Mini PC, within Amazon's 30 days: Ubuntu 24.04 and `docs/software.md`; it joins the router by Wi-Fi; set the BIOS to
  power on when power returns and check it over ten cycles of its adapter. Then the timing check, `tools.timing_check`,
  as `docs/software.md` gives it. It runs the simulated robot under the daemon unit's own user, priority and real-time
  limit, stands it, turns it in place for ten minutes while it polls status at the skills' rate, and prints one PASS or
  FAIL. Above the verdict it prints what python-can costs a tick on this machine (22 sends and their replies on the virtual interface `vcan0`) and the tick budget, the daemon's own work per tick at 99% plus that CAN cost; the check fails above 3 ms, 0.75 of the 4 ms period, and is inconclusive without `vcan0` (review 2026-12-01, TKC-4). Write both lines in the arrival record beside the tick gaps:

  ```sh
  sudo cp config/tk1-timing.service /etc/systemd/system/ && sudo systemctl daemon-reload
  sudo modprobe vcan && sudo ip link add vcan0 type vcan && sudo ip link set vcan0 up   # for the CAN cost in the tick budget
  sudo systemctl start tk1-timing
  stress-ng --cpu 3 --taskset 0-2 --timeout 660s &
  uv run --frozen python -m tools.timing_check
  ps -eLo tid,cls,rtprio,psr,comm | grep FF     # one line: the control thread, on core 3
  grep VmLck /proc/$(systemctl show -p MainPID --value tk1-timing)/status   # the daemon's locked memory, not 0 kB
  cat /sys/class/thermal/thermal_zone*/temp     # every zone under 85000 (85 C)
  sudo systemctl stop tk1-timing
  ```

  Pass: `tools.timing_check` prints PASS, `ps` shows only the control thread as FF, on core 3, `VmLck` reads more
  than 0 kB (the daemon's `mlockall` held: at 0 kB the control thread can wait on a page read back from swap), and no
  thermal zone reads 85 C or more at the end. Do not start the daemon from a shell for this: a login shell's real-time priority
  limit is 0 (Ubuntu's `RLIMIT_RTPRIO`), the kernel refuses the control thread's SCHED_FIFO, and the check then times
  an unprioritised thread. The check turns in place rather than walking forward so it exercises the 50 Hz policy and
  250 Hz control loop continuously in one spot without depending on gait clearance or pre-retrain forward-walk overload
  trips that have nothing to do with this machine. Not yet run on Linux; the first run on the N100 is the proof of the command itself.
- CAN hub, the week it lands, before any actuator: jumper can0 to can1 and can2 to can3 (H to H, L to L, the 120 ohm
  DIP switch of each of the four channels on, and any switch marked BOOT left off: on RobStride's USB-CAN boards the
  first DIP switch is BOOT, which holds the device in its bootloader with no CAN, and reads as a dead hub). Send on can0 and can2 and listen on can1 and can3: run `cangen can0 -e -L 8 -g 0.33` and
  the same on can2 for 10 minutes, with `candump -t d any > logs/bench/hub.log`, and `ip -s link` before and after.
  Each bus then carries 3,030 frames a second, a leg bus's load (6 commands and 6 replies every 4 ms is 3,000), and
  the hub moves 6,060 sent and 6,060 received, 12,000 a second against the whole robot's 11,000; one bench actuator
  is 500. Pass: no ENOBUFS from `cangen`, no RX drops, no bus-off, no gap over 2 ms in the log, and the count holds:
  in `ip -s link`, can1's RX packets rose by exactly what can0's TX packets rose by, and can3's by can2's. Then the
  power board's port: move the jumper from can1 to can4, with can4's 120 ohm DIP on, run `cangen can4 -e -L 8 -g 0.33`
  for one minute, and can0's RX equals can4's TX; then `cangen can0 -e -L 8 -g 0.33` for one minute, and can4's RX
  equals can0's TX.
  Last, a margin run that gates nothing: jumpers back as at the start and the same `cangen` on all four of can0 to
  can3 at once, 10 minutes. That is 6,060 frames a second on each bus, 79 to 97% of what 1 Mbit/s carries and twice a
  leg bus's load, so a transmit queue that fills there is the bus, not the hub. Record what it does (ENOBUFS, drops,
  the longest gap) and go on whatever it shows.
  Unplug and replug the hub three times and note with
  `udevadm info /sys/class/net/can0` whether can0 to can4 keep their ports; if not, pin them with a udev rule before
  C1. Record the figures beside C1. The same check is a condition of order 4 (section 9).
- Power board and hub, the day they land: record the board's silk-screened revision (the repo holds the V1.3 manual and STEP,
  whose picture is marked `POWER_V1.2`), and measure both hole patterns with calipers against `cad/torso.py`:
  `POWER_BOARD_HOLES` 80 x 100 mm and `CAN_HUB_HOLES` 43 x 57 mm. The power tray T04 is cut from them in order 2, so a
  board or hub that differs is corrected there before order 2. With the key out, measure the pitch of the 5 V, 12 V
  and 24 V output sockets (3.0 mm, Micro-Fit 3.0) and seat one of the board-plugs line's pigtails in the 5 V socket:
  it goes in and latches. Look at the hub's USB socket (USB-C) and the board's CAN LINK header (GH1.25, 1.25 mm
  pitch). Then C1's board-alone stage the week they land.
- Actuators: C3 the week they arrive, C4 on the RS02 and the RS03 before day 30. The RS03 is the legs' own model,
  bought early so that its fit, its hold and C4a's proof-load are on record before order 4 is paid for; left in its
  box it proves nothing and its return window closes.

Keep a receiving log from the first parcel, `logs/receiving.csv`: one row for each line that arrives, with the order,
the seller, the part, the day it arrived, the day its return window closes, the check that clears it (an arrival
check above or a commissioning step) and that check's result. An actuator's row also carries its serial number, the
CAN id it was given and the firmware version C3 read. The placement tables are built around those window dates; the
log is where they are when a part misbehaves in week five.

### Placing order 2

Order 2 is placed in two steps, because Amazon's 30-day window starts when a part arrives and the parts that load an
actuator take two to three weeks longer than the actuator. `docs/bom.md` lists every cart under "Order 2 carts".

Before the SendCutSend cart goes in, read the height of the pack fuse block's cover, LFT30060FBC, on Littelfuse's drawing against the 10.6 mm over the bare block that T04 leaves (section 6): a taller cover changes `FUSE_BLOCK` in `cad/torso.py` before T01 and T04 are cut (Neon re-check 2026-12-02, tk1-hardware-1 F8). The servo feed's 5 A MINI in this order is enough for the stand on the tether, but the packs do not go in behind it: if the packs are to come in this order, the owner's choice of a fuse that breaks their fault current, and its holder's place on T04, comes before this cart too (section 11; Neon re-check 2026-12-02, tk1-hardware-5 R5-3). Read the packs' size on the seller's page against `BATTERY` in `cad/torso.py`,
45 x 157 x 52 mm (thick, long, tall), which the battery tray P04 and the torso around the packs are cut for. Nobody has
checked that size against the pack yet, and P04 is not ready to cut for any pack: its nine strap slots lie under 45 mm
packs, so no strap passes around them, and a pack over 47 mm thick overhangs its floor (Neon review 2026-12-02, M14).
Where the straps go is settled with the pack, before P04 goes in this cart; `tests/test_neon_2026_12_hardware_cad.py`
holds it open. `cad.check` finds no clash between solids with packs up to 48 x 158 x 52 mm, which says nothing about the
straps: a different listed size goes into `BATTERY` and through `cad.check` and that test before P04 is cut.

| When | Seller | What | Why then |
|---|---|---|---|
| Day 0: the day the bench gate passes | JLCCNC | A01, A02, A03, A07, A10, A11 and the RS00 bench converter X12 | 2 to 3 weeks plus customs, the slowest cart: everything else waits on it |
| Day 0 | JLC3DP | H01, H02 and H04 | 2 to 3 weeks |
| Day 0 | Xometry | One more L03_L and one more L08_L, C4b's plates | 1 to 2 weeks |
| Day 0 | SendCutSend | T01 to T06, P04, A05, X07 and X08, with countersinking, bending and the clinch nuts section 3 names | About a week plus the services |
| Day 0 | OpenELAB | The servos, the servo adapter and the wrist cameras | 1 to 3 weeks |
| Day 0 | RealSense reseller, Newegg | The D435i and the stereo camera | Each is checked alone on arrival, and the top-half gate waits on the D435i: check its stock before the bench gate is called passed |
| Day 0 | DigiKey, Gordon Electric Supply or RS, Mouser, CNHL, any hobby store | The servo converter and its feed, the Class T fuse, block and cover, the packs, the charger, the LiPo bag and the pack alarms | A week or so each; the packs' own check is in section 11 |
| Day 0 | Amazon | The 24 V to 12 V converter, the 12 V to 5 V converter, the USB hub, the speakerphone, the phone's PD module, the arm and head leads, the torso wiring line, the gate props | 2 to 5 days; no return window matters here before the arrival checks below |
| Day 0 | McMaster-Carr, Home Depot, makerspace | One pack of each fastener size with a count in `fasteners.csv`'s `order_2` column, skipping rows installed by SendCutSend (`PEM S-M3-1`, `PEM S-M4-0`); the hoist's lumber and hardware (`docs/fixtures.md`); the prints X10 and T07 and the SO-101 gripper files | The hoist is built and drop-tested while the parts are in the post |
| Any time | owner | The iPhone 16 Pro | Already owned: install `ios/TK1Face` on it while the parts are in the post |
| When JLCCNC's tracking shows the parcel shipped, not before | Amazon (RobstrideDynamics) | The three RS02, three EL05, one RS00 and one RS06 | 2 to 5 days. Ordered on day 0 they would arrive two to three weeks before the parts that load them and their windows would run out on the shelf |

Order-2 arrival checks, each inside its seller's return window:

- Every actuator: C3 the week it lands (ID, firmware version recorded, the angle check, the free-output fit).
- The RS00 and the RS06: C4's hold on their rings (X08 with X12, X07 with X10) and, for the RS06 and the order-1 RS03,
  C4b on the L08 and L03 plates, all before day 30. X12 comes from JLCCNC, which is why the actuators wait for its
  parcel.
- The order-1 RS00 and EL05 cannot be held under load before their own windows close: X08 and X12 come with order 2,
  weeks later, and nothing holds an EL05. C3 on arrival is all the proof order 1 gives of those two units; a fault
  found later is a warranty claim, not a return.
- The six arm actuators not used in C4 are first loaded in the arm at C7, after their windows. C3 is their arrival
  check; keep C3's logs with the order numbers.
- Cameras, the week they land: the D435i, the stereo camera and both wrist cameras all streaming at once for 10
  minutes, the D435i and the stereo camera on the mini PC's own ports and the wrist cameras on the USB hub, with
  `rs-enumerate-devices -c` showing the D435i on USB 3. A camera that drops out, or a hub that cannot carry both
  wrist cameras, goes back now.
- The 24 V to 12 V converter, the day it lands: meter its input negative to its output negative, under 1 ohm. An
  isolated one goes back: section 7's grounds rest on one negative through it.
- Servos: C5's id step on each, the day they land.
- Packs: section 11's arrival check.

### Placing order 4

Before the Xometry cart goes in, note that **L08 and L09 are not ready to cut for the ankle block until owner decision
D8 is settled**: their eight end M3 countersinks (four on L08 and four on L09; 6.9 mm ISO 10642 rim diameter centred
3.175 mm from the rear plate end on L11's 6.35 mm mid-plane and 3.35 mm from the front plate end on L10's 6.70 mm
mid-plane) break out of the plate ends by 0.275 mm rear and 0.10 mm front, leaving part of
each flat head unsupported on a feather edge (Neon review 2026-12-02, M14; `tests/test_neon_2026_12_hardware_cad.py`
holds this open as a strict xfail). Lengthening L08 and L09 to keep the 6.9 mm cones inside the ends closes the
foot-tab clearances (`FOOT_GAP = 2.4 mm` rear between L11 and L14's rear tab and `FRONT_FOOT_GAP = 2.05 mm` front
between L10 and L14's front tab), so before L08 and L09 go
into this cart the owner must choose between: (a) replacing the eight end M3 flat heads with low-profile button/socket
heads or M2.5 flat heads without lengthening the plates, (b) using thicker L10/L11 cross-plates with inset screw
centres or smaller 6.0 mm cones, or (c) lengthening L08/L09 and shifting L14's tabs outward. L08's eight RS06 actuator
countersinks stay at least 2.56 mm inside the plate, so order 2's single `L08_L` plate used only for C4b's RS06 thermal
hold is unaffected.

Order 4 follows the same rule. Day 0, the day the top-half gate passes: JLCCNC (L01, L02, L05 to L07, L10 to L13, plus L16 if C3 sets `locate_hip_pitch != locate_knee`),
Xometry (L03, L04, P02 with P02's four clinch nuts, and L08/L09 once D8 above is settled), SendCutSend (L14), the bearings, standoffs,
fasteners, the neoprene, and the two H7 reamers if they were left out of order 1. When JLCCNC's parcel has shipped: the twelve actuators on Amazon. Before
day 0, check that six RS03s can ship in one order. On arrival, measure an M4 screw of 16 mm or longer under its head with the calipers, turn it in by hand until it stops in each end of every standoff, and measure what stands out: its length less that is at least 11.4 mm. Most screws' points are shorter than two pitches, so a good standoff can stop one between 10.0 and 11.4 mm: check such an end again with a spare whose point is filed flat back to its first full thread, which passes at 10.0 mm in (Neon re-check 2026-12-02, tk1-hardware-7 R7-3). The plates' M4 flat heads are sized to 10 mm of full thread (`cad/lib/hardware.py`'s `STANDOFF_THREAD`), and a screw's point lacks up to two pitches of thread, 1.4 mm (`cad/lib/build.py`'s `POINT_PITCHES`), so a screw in 10 mm proves only 8.6 mm; a depth gauge reads the drilled hole, which a tap's lead leaves short of full thread by up to three pitches (Neon re-check 2026-12-02, tk1-hardware-4 R4-2, tk1-hardware-6 R6-4). One that stops short goes back. C3 on every actuator the week it lands; the leg models
were held under load in C4 and C4b on the units bought early, so these twelve get C3 inside their windows and their
first load in the hoist at C9.

## 3. Getting the custom parts made

| Process | Vendor | Upload | Settings |
|---|---|---|---|
| CNC | JLCCNC | `cad/out/step/<ID>_L.step` and `_R.step` (unhanded `X12.step`), plus `cad/out/drawings/<ID>.pdf` for the 9 dowelled parts (10 with `L16` if `locate_hip_pitch != locate_knee`), `A03`, `A07`, `L10`, `L11`, and `X12` | 6061-T6, bead blasted, no anodizing. Default STEP-only tolerance is length-banded ISO 2768-m (±0.10 mm to 6 mm, ±0.20 mm >6..30 mm, ±0.30 mm >30..120 mm, ±0.50 mm >120..400 mm). For the 9 dowelled parts (`A02`, `A11`, `W06`, `L01`, `L02`, `L05`, `L06`, `L12`, `L13` — 10 with `L16` if C3 sets `locate_hip_pitch != locate_knee`), select JLCCNC's **±0.02 mm precision CNC tolerance tier** in checkout and upload `cad/out/drawings/<ID>.pdf` for the locating slots (`A02`, `A11`, and any leg joint switched to `locate_*=True`) and 3-pin dowel bolt circles (`L01`, `L02`, `L05`, `L06`, `L12`, `L13`, `W06`, plus `L16` when emitted; `L02.pdf` also calls out the 3.66 ±0.10 mm hip-roll counterbore floor from the RS03 datum face). For `A03` and `A07` (5.60 ±0.05 mm EL05 output stacks), select JLCCNC's **±0.05 mm CNC tolerance tier** and upload `A03.pdf` / `A07.pdf`. Upload `L10.pdf`, `L11.pdf`, and `X12.pdf` alongside their STEPs for shop tapped-thread callouts. All H7 and round F7 pilot bores (`3.8`/`2.8`/`18.8 mm`) are modeled directly in the STEP; paste the part notes from `parts.csv` into the order notes for tapped threads and bench-reaming pilots |
| Laser | SendCutSend | `cad/out/dxf/<ID>.dxf` (`T02`, `T06`, `X01`, `X07`, `X08`, `X09`, `X14`, `X15`, `X16`, `S01`, `S02`, `W01`, `W02`) and `<ID>_L.dxf` & `_R.dxf` (`T03`, `W03`, `W04`, `W07`) | 6061-T6 or 5052-H32 at the thickness in `parts.csv`. Add their tapping service on the holes the notes name, their countersinking where the table below says so, and their hardware insertion for the clinch nuts: four PEM S-M4-0 in S01 and in W02, two PEM S-M4-0 in P04 for the pack fuse's DIN rail, and two PEM S-M3-1 in P04 for the IMU carrier T07, all pressed in from below, as the notes say. If the app lists no S-M3-1, take the M3 clinch nut it offers for 0.080 in 5052 and put its name and hole size in `cad/torso.py` (`IMU_NUT`, `IMU_NUT_HOLE`) before uploading P04 |
| Laser, 0.160 in | Xometry | `cad/out/dxf/P02.dxf` and `<ID>_L.dxf` & `_R.dxf` (`L03`, `L04`, `L08`, `L09`) | L03, L04, L08, L09 and P02, 6061-T6: all order 4, and C4b's two test plates in order 2. SendCutSend and OSH Cut stock 6061-T6 at 0.125 and 0.187 in and nothing between. P02 takes four PEM S-M4-0 clinch nuts from below: ask for hardware insertion in the quote, and if Xometry will not, press them in with the bench vise, each nut squeezed square between the bare jaws until its head sits flat on the plate. `tools.bom` sends each cut part to the first vendor that stocks its material at its thickness |
| Sheet | SendCutSend | `cad/out/dxf/<ID>.dxf` (`P04`, `T04`, `T05`) and `<ID>_L.dxf` & `_R.dxf` (`L14`, `T01`, `A05`) | Bending service, 5052-H32. The flat patterns use SendCutSend's own bend radius and K-factor for each thickness, from their bending calculator. Bend lines are on layer BEND, all bends 90 degrees. Upload the DXF, not the STEP: the folded models have sharp corners, which their app rejects |
| MJF | JLC3DP | `cad/out/step/H01.step`, `H02.step`, `H04.step` | MJF PA12, natural grey |
| Print | makerspace | `cad/out/step/X02.step`, `X03`, `X06`, `X10`, `X11`, `X13`, `T07`, SO-101 gripper files | PA6-CF at **100% infill** for `X02`, `X10`, and `X11` (dry nylon first; `X02`, `X10`, and `X11` carry C4/C4a clamp and stall/proof loads — with no PA6-CF printer, order `X02`, `X10`, and `X11` from JLC3DP in MJF PA12 like `H01`). PETG at **100% infill**, flat, underside down, for `T07` (the IMU carrier, as its note says). PETG at **4 walls, 30% infill**, open side up, for `X13` (mains cover). PETG at **5 walls, 40% gyroid** for the remaining prints (`X03`, `X06`, SO-101 gripper files) |
| Stock | cut by hand | `cad/out/dxf/L15_L.dxf` and `L15_R.dxf` (1:1 cutting template) | 3 mm neoprene rubber sheet (60A to 70A), cut by hand to the DXF outlines and bonded to L14 with contact cement |

The DXFs cut every countersunk hole as its plain clearance hole. The `countersinks` column of `parts.csv` lists each
part's countersinks, read from its STEP: count, screw, cone diameter, depth, and the face as the DXF shows it,
looking down at it. The 90 degree countersink bit set in the tools line goes to 19 mm.

| Parts | Countersinks cut by | Why |
|---|---|---|
| X01, X07, X08, X09, A05 | SendCutSend's countersinking service | 0.125 in or thicker and at most 60% of the thickness deep, their limits |
| L03, L04, L08, L09, P02 | Xometry, if the quote offers it from the STEP; otherwise by hand | Xometry's laser pages do not mention countersinking |
| T01 | SendCutSend's countersinking service, on the outer face before bending | 0.125 in sheet, their M3 cone 6.0 mm across and 1.35 mm deep, 43% of the thickness: inside their limits. The heads seat in T01 with T03 behind it and may stand up to 0.36 mm proud of T01's outer face, where nothing seats |
| S01, S02 | By hand | The M8 cones are 4.45 mm deep in 6.35 mm plate, 70%, over SendCutSend's 60% limit. Cut them on the makerspace's drill press with the 19 mm bit; a hand drill wanders on a cone this size |
| CNC parts | The machine shop, from the STEP | JLCCNC machines them with the part |

Three things to settle in SendCutSend's app before paying for order 1 (their pages, read 2026-11-19):

- Tapping. Their tapping page asks for an M4 hole drawn at 0.134 in (3.41 mm); the DXFs cut M4 tap holes at 3.3 mm.
  If the app will not put an M4 tap on X09's eight holes, order X09 untapped and tap them by hand with the M4 tap in
  the tools line, ten minutes' work.
- M8 countersinks stay on the drill press, S01's four and S02's four. Their chart lists an M8 90 degree cone, 16 mm
  across and 3.94 mm deep, which leaves an M8 flat head's rim up to 0.95 mm proud, and their service takes parts no
  larger than 14 x 46 in: S02 is 360 mm square, 14.17 in, so the app refuses it. There is nothing to try in the app.
- Resized holes. Their service resizes the hole under a cone to its own minor diameter, whatever the DXF draws:
  3.18 mm under an M3 cone, 4.04 mm under an M4 cone, 8.00 mm under an M8 cone. The DXFs draw 3.4, 4.5 and 9.0 mm. So
  X01's eight M4 holes arrive at 4.04 mm, 0.03 mm a side larger than the screw's thread, and the M3 holes of X09 (and
  of X07 in order 2), ordered with the M4 cone, arrive at 4.04 mm; X08's, with the M3 cone, at 3.18 mm. A laser
  position error of 0.1 mm can then stop a screw from starting. Arrival check 5 below finds that before anything is
  tightened.
- Time. Countersinking, tapping and hardware insertion each add 1 to 2 days: S01 takes hardware, X01 and X09
  countersinks, X09 taps. "About a week" is the best case.

Parts marked "left and right mirror pair" need both files. They are mirror images, not copies.

When they arrive, check before assembly:

1. Hold each part over its drawing in `cad/out/drawings` and count holes.
2. Ream every H7 hole and round F7 dowel hole to size. No vendor here holds IT7 (neither H7 nor F7, 10 to 21 um
   bands): JLCCNC's default STEP-only tolerance is length-banded ISO 2768-m (±0.10 mm to 6 mm, ±0.20 mm >6..30 mm,
   ±0.30 mm >30..120 mm, ±0.50 mm >120..400 mm), its high-precision tier with an uploaded 2D
   callout PDF (`cad/out/drawings/<ID>.pdf`) holds ±0.02 mm, and a laser holds about ±0.13 mm. Every H7 hole and every
   CNC round F7 dowel hole is therefore modeled 0.2 mm small (`3.8`, `2.8`, `18.8 mm`) directly in the exported `.step`
   and `.dxf` files and reamed on assembly with the tool kit's reamers: the 19 H7 bearing bores in L02, L07 and the foot
   (L14, after bending, which distorts it); the 4 H7 zero-pin holes in L01 (blind, 4 deep: the chucking reamer reaches
   within half a millimetre of the bottom, which is enough for a locating pin), L02, L04, L07, L09, L11, L14 (after
   bending), and P02; the round 4 F7 output dowel holes (3.8 mm pilots) in A02 (order 2) and L01, L02, L05, L06 and L12
   (order 4; separate from the 4 H7 zero-pin holes on L01 and L02 — use the 4 F7 reamer on output dowel circles and the
   4 H7 reamer on zero-pin holes); and the round 3 F7 output dowel holes (2.8 mm CNC pilots) in A11 (order 2), W06
   (order 3), and L13 (order 4). On the laser/sheet mates — wheel discs W03/W04/W07 (order 3) and foot L14 (order 4) —
   the three dowel holes are intentionally omitted (left solid) in the exported laser `.dxf`/`.step` files so every laser
   hole stays `>= 50%` of plate thickness and no `±0.13 mm` laser pilot runout eats the `0.10 mm` radial ream stock:
   concentrically register each solid laser/sheet part to its **un-reamed** `2.8 mm` CNC adapter (`W06`, or `L13` on the
   outboard `+X` face of bare bent `L14`, before pressing the F626 bearing or bonding sole `L15`) using two opposite
   `3.4 mm` drill-bit shanks in two opposite M3 clearance holes and clamp flat with C-clamps, transfer-drill `2.8 mm`
   through the CNC pilots, then match-ream the clamped stack together in one `3 F7` pass (section 4). For the
   9 dowelled CNC parts (10 with `L16` if C3 sets `locate_hip_pitch != locate_knee`), select JLCCNC's ±0.02 mm precision CNC tier and attach each part's
   2D callout PDF (`cad/out/drawings/<ID>.pdf`) alongside the STEP so the two located parts' non-reamable elongated
   slots (`A02` at 4.035 ±0.020 mm; `A11` at 3.030 ±0.020 mm — always leaving at least +0.002 mm slip
   clearance over an m6 dowel; ease any burr on the flat slot walls with a needle file) and the seven 3-pin dowel bolt
   circles (`L01`, `L02`, `L05`, `L06`, `L12`, `L13`, `W06`, plus `L16` when emitted) are held to ±0.02 mm rather than default length-banded
   ISO 2768-m (±0.10 to 6 mm, ±0.20 mm >6..30 mm). Likewise,
   select JLCCNC's ±0.05 mm CNC tier and attach `A03.pdf` / `A07.pdf` for the 5.60 ±0.05 mm EL05 output stacks, and
   attach `L10.pdf`, `L11.pdf`, and `X12.pdf` for shop tapped-thread callouts. This
   keeps every CNC part at JLCCNC, about $700 under the only vendors quoting IT7 (Xometry for L01, PCBWay for L02 and
   L07).
3. Every reamed H7 hole accepts its bearing or zero pin with thumb pressure, no wobble; every reamed F7 dowel hole and
   machined locating slot slides freely onto its m6 dowel by hand, with zero press force against the output bearing.
4. Weigh every part and write the mass into `tools/mass_table.csv` (`weighed_g` column). `cad.export` keeps what you write there.
5. X01 and the RS03, before any screw is tightened: start all eight M4 flat heads through X01 into the RS03 by hand.
   Every one must pass its hole and turn in freely with the plate lying flat on the actuator. If one binds, open
   X01's eight holes to 4.5 mm with the hand drill, from the face without the cones (the cones are untouched), and try
   again. Do the same with each adapter ring and its actuator; a ring's M3 holes open to 3.4 mm.

## 4. Hardware standards

- Buying: `fasteners.csv` gives each fastener's count for each order (`order_1` to `order_4`) plus its exact
  `torque` and `threadlocker` policy on every row. Buy each order's counts plus 10%, at least two spares of each,
  skipping rows already supplied by Misumi (`HBLFSSW8-SET`) or installed by SendCutSend (`PEM S-M3-1`, `PEM S-M4-0`;
  Order 4 keeps the P02 `PEM S-M4-0` row budgeted as a fallback in case Xometry does not install them).
- Screws: 12.9 socket heads and 10.9 flat heads, M3 and M4, the lengths in `fasteners.csv`. The CAD picks
  each length so it engages at least one diameter and stops 0.6 mm short of the bottom of the actuator's thread, or,
  in a blind hole of ours, of the full thread a bottoming tap leaves three pitches above the drilled depth: L10's
  and L11's blind holes are tapped with one, as their notes say; X12's are tapped through.
  A flat head's depth depends on its head as well, so its length is the longest that cannot reach the bottom even
  as the smallest head the standard allows on the longest screw its length tolerance allows.
  A screw that bottoms out before it clamps means the wrong length came out of the bag.
- Torque: dual-bound VDI 2230 nut factors by head geometry for steel screws into 6061-T6 aluminum — flat-collar ISO 4762 socket heads use K = 0.14..0.20 (wet Loctite 243 K = 0.14 for thread-strip checks <= 70% robot / <= 50% bench and EL05; dry K = 0.20 for clamp, friction, and separation checks), while 90° ISO 10642 countersunk flat heads include the 1/sin(45°) cone wedge factor at K_csk = 0.175..0.28 (wet-cone K_csk = 0.175 for strip checks; dry-cone K_csk = 0.28 for clamp and friction checks). M3 into 8 mm actuator housings (RS02, RS06, EL05, including bench rings X07 and X09) 1.0 N·m (holds >= 58 N·m of friction on RS02/RS06 and 13.7 N·m of friction on EL05 at K_csk = 0.28) — and the same 1.0 N·m for the ankle block side M3x10 flat heads (L08/L09 into L10/L11 edge-tapped holes), M3 into robot RS00 housings (L10, A03, W05) 0.6 N·m (6.70 mm CNC walls for ISO 2768-m ±0.20 mm, shallow 5 mm threads; 16.1 N·m of friction across six flat heads on the 50 mm bolt circle at dry-cone K_csk = 0.28, > 14 N·m RS00 peak, at 0.60x strip), M3 into bench ring X08 (RS00 housing) 0.35 N·m (9.4 N·m of friction across six flat heads at K_csk = 0.28, keeping bench ring X08 under half of worst-case strip load), M3 into RS00 outputs 0.4 N·m (shallow 5 mm output threads; sort W06's six M3x25 wheel screws to 25.0 mm or longer with calipers as `fasteners.csv` states to hold 0.55x strip under ISO 2768-m ±0.20 mm; L14 and W03/W04/W07 carry peak torque on three through-dowels (two in `locate_rs00` mode) while A05 holds 8.1 N·m of friction across six socket heads at K = 0.20), M4 into robot RS03 housings (L01, L03) 2.2 N·m (116 N·m of friction at K_csk = 0.28) — and the same 2.2 N·m for the thigh and shin M4x12 standoff flat heads (L03/L04 and L06/L07 into the 60 mm and 70 mm standoffs), M4 into the bench RS03 housing through X01 1.2 N·m — and the same 1.2 N·m bolting bench adapter rings (X07, X08, X09) to X01 (keeps preload under half of worst-case strip load across the 1/4 in laser plate's tolerance while holding 63 N·m of friction at dry-cone K_csk = 0.28), M4 into robot RS outputs 1.3 N·m for ISO 4762 socket-head joints (L01, L02, L06, A02; keeps preload <= 68% of worst-case 6061-T6 thread strip load at K = 0.14), M4 flat heads into undowelled A01 shoulder pitch output 1.8 N·m (at conical K_csk = 0.175..0.28, keeps preload at 0.61x <= 0.70x worst-case strip load while holding 17.4 N·m of friction > RS02 17 N·m peak and >= 1.9x the 9 N·m arm limit), M4 into bench-fixture RS03 and RS02 X02 outputs 0.8 N·m, RS06 X02+X10 output 0.65 N·m, and C4a proof-load lever X14+X15/X16 outputs 0.75 N·m (every X02 output screw sits on a DIN 125 M4 washer, keeping PA6-CF bearing stress at <= 29.9 MPa at K = 0.14 / <= 21.0 MPa dry at K = 0.20, every bench output under half of worst-case strip load at K = 0.14, and friction above every C4 stall hold and C4a separation load at K = 0.20; sort X02+X11 M4x16, X02+X10 M4x18, and X14+X15/X16 M4x20/M4x25 screws to nominal length or longer as `fasteners.csv` states), M4 into a robot EL05 output 0.35 N·m (sort A03 and A07 M4x8 screws to 8.0 mm or longer as `fasteners.csv` states; C3's EL05 gauge-bar M4x12 screws are sorted to 12.0 mm or longer and fitted finger-tight only, never 0.35 N·m), M4 into X12 0.8 N·m (on a DIN 125 washer, tapped through, it holds the M4x12 by at least 4.35 mm, 2.95 mm of it full thread past the point, keeping PA6-CF bearing stress at 29.9 MPa at K = 0.14 / 21.0 MPa dry and holding 10.8 N·m of friction > 3x RS00 3.6 N·m C4 stall and > X12->RS00's 8.1 N·m M3 friction), M3 into the RealSense 0.35 N·m (capped below Intel's 0.4 N·m aluminum-bracket maximum in datasheet 337029-017 revision 023, Figure 10-9, on DIN 125 M3 washers over H02's MJF PA12 rib — keeping PA12 bearing stress at 19.8 MPa <= 25 MPa dry at K = 0.20 / 28.3 MPa <= 30 MPa at K = 0.14, sorted to 6.0 mm or longer), M5 into W01 2.0 N·m (W05 wheel motor mounts, M5x14 on DIN 125 washers into 6.35 mm 6061-T6: 0.59x <= 0.70x conservative strip load at K = 0.14 under ±0.20 mm CNC tolerance, 4.0 kN clamp per mount at K = 0.20; never standard 4–8 N·m M5 torque), M6 idler
  axles 4 N·m. The EL05's output thread is only 3 mm deep, so A03 and A07 are sized for
  the screws to engage 2.4 mm, and 2.2 N·m would strip it. Use the torque tool whose range holds the value, not the bottom mark of the
  larger one: the low-range driver (0.3 to 1.2 N·m) sets 0.35, 0.4, 0.6, 0.65, 0.75, 0.8, 1.0 and 1.2 N·m, the 1 to 6 N·m driver sets 1.3, 1.5, 1.8, 2.0, 2.2 and 4 N·m, and the 1/4 in. drive click torque wrench (5 to 25 N·m, with its 13 mm socket and hex bit adapter) sets the 12 N·m M8 screws.
- Torques that are not the list's: the four waist tab screws, M4 into the lower module's clinch nuts, 1.5 N·m,
  started by hand, with Loctite 222 and never 243: a clinch nut turns out of its plate at 2.37 N·m, and on legs it
  sits under P02 where nothing can hold it. P04's two M4 pack-fuse DIN-rail screws into its PEM S-M4-0 clinch nuts take
  the same 1.5 N·m cap, started by hand, with Loctite 222 and never 243 (same 2.37 N·m clinch-nut torque-out, directly
  above the left hip-yaw RS02). The two M8 lift screws 12 N·m, from below with the 1/4 in. drive click torque wrench and 13 mm socket, the eye
  nut held. Every M8 of the stand 12 N·m (and every M8 of the wheeled base the same 12 N·m, with the 1/4 in. drive click torque wrench and hex bit adapter): the column's end screws, the brackets' screws into their T-nuts, and the
  M8 bolts with nylocs through S01, S02, W01 and W02. The sheet-metal through-bolts with nyloc nuts, M3 1 N·m and M4
  2.2 N·m, no Loctite: the nylon is the lock. The M6 bolts through the base board: snug until the washers seat on the
  plate, no further, since plywood crushes (no Loctite). Printed-part, electronics, and servo fasteners take **snug**
  by hand with the L-key's short arm and no torque driver (as `fasteners.csv`'s `torque` and `threadlocker` columns
  record): the BNO085's four M2.5 screws in T07's printed pilots, the SO-101 printed gripper body's four M3x6 screws
  into A07, the bench feet X03's four M5x40 nyloc clamp bolts, X13's four M4x8 side screws into the bench supply and
  two M3x14 DD11 inlet flat heads with nylocs, the stereo camera's four M2x8 pan heads, the neck pan and tilt servos'
  M2 self-tapping screws, and all M3 nylon PCB through-bolts (all **no Loctite**); T07's own two M3 screws into P04's
  clinch nuts and the H01/H02 servo-horn M3 screws clamp printed parts into metal threads (**snug** with **Loctite 222**,
  never 243). Screws into brass heat-set inserts in printed parts (X02's two M5x12 bar-clamp screws at
  most 1.5 N·m, and H04's two M3x8 phone end-clip screws on DIN 125 washers into H02 at most 0.35 N·m): snug with the L-key's short arm,
  **no Loctite** (cured Loctite 243 breakaway torque exceeds a brass heat-set insert's torque-out in printed PA6-CF/PA12
  and spins the insert out of its boss). C3's gauge-bar screws (RS02, RS00, and EL05): finger-tight only, no torque driver and
  no Loctite (on the EL05, the rolled bar's ±0.15 mm tolerance leaves as little as 0.60 mm of worst-case full thread,
  where 0.35 N·m would reach 0.74x conservative strip load at K = 0.14).
- Loctite 243 on every screw into metal except the cases above (222 into a clinch nut or servo horn clamping a printed part, none on a nyloc/plain/nylon nut or nylon screw, none
  into a print or clamping a printed/plastic flange without Loctite 222 — including the five temporary printed-plastic bench output fasteners on X02, X10, and X11 — and none into a brass heat-set insert in a printed part such as X02 or H02), then a line of paint pen across the head and the part, so a screw that backs off shows.
- Dowels: ISO 2338 m6, set into the actuator's output holes first with a drop of Loctite 603 retaining compound,
  then the part slides over them by hand. The vendor drawings give those holes as `4 mm +0.1/0` (`4.000..4.100 mm`,
  RS03 and RS02) or `+0.05/0` (`4.000..4.050 mm`, RS06), and the RS00's `3 mm` with no tolerance. Because a `4 m6`
  pin runs `4.004..4.012 mm`, those `+0.05/0` and `+0.10/0` drawing bands are **not** universally slip-fit or
  `>= 0.03 mm` wet-clearance: on RS06 (`+0.05/0`), the lower 24% (`4.000..4.012 mm`) interferes by up to `-0.012 mm`
  and 84% (`4.000..4.042 mm`, midpoint `+0.013 mm`) leaves `< 0.030 mm` clearance over max `4 m6`; on RS03/RS02
  (`+0.10/0`), the lower 12% interferes and 42% leaves `< 0.030 mm` clearance. Whenever a hole is loose over the pin,
  only the Loctite 603 holds it: on L01 the hip yaw output faces down and a loose pin could work out into the hip. Let
  the compound cure (an hour) before the part goes on. C3 therefore gauges **all four** loose-dowel actuator models
  with both `3.00–3.05 mm` and `4.00–4.05 mm` pin gauges (`0.01 mm` steps) before placing orders 3 and 4 (review
  2026-12-01, TKM-3; OPUS-R13-4; NEON-R14-3).
  The two located arm joints (`A02` on the shoulder roll RS02 and `A11` on the elbow RS00, where screw friction already
  exceeds the joint torque limit) take two dowels each, not three: the part has one round hole (modeled 0.2 mm small in
  STEP and reamed to F7 on assembly), one finished slip-fit locating slot (`4.035 ±0.020 mm` on `A02`, `3.030 ±0.020 mm`
  on `A11`, ordered on JLCCNC's ±0.02 mm precision CNC tier with the 2D callout PDF since a slot cannot be reamed),
  and its third hole opened 0.2 mm taking no dowel. `fasteners.csv` counts them.
  All seven three-pin torque-dowelled joints — the five 4 F7 leg joints (`L01`, `L02`, `L05`, `L06`, `L12` on RS03,
  RS02, and RS06, where peak joint torque reaches 17 to 60 N·m) and the two 3 F7 RS00 through-dowelled stacks
  (`L13`+`L14` ankle roll in order 4 and `W06`+`W03`/`W04`/`W07` wheels in order 3, 14 N·m peak) — have all three CNC
  round dowel holes modeled 0.2 mm small (`3.8 mm` / `2.8 mm`) directly in STEP (ordered on JLCCNC's ±0.02 mm precision
  CNC tier with `cad/out/drawings/<ID>.pdf` calling out true position within ±0.02 mm on each pin circle). Ream the five
  4 mm CNC leg parts (`L01`, `L02`, `L05`, `L06`, `L12`) to 4 F7 with the kit's chucking reamer. Do **not** pre-ream
  `L13` or `W06` before drilling their laser/sheet mates: `L14` and `W03`/`W04`/`W07` are cut solid at the dowel
  locations (no laser pilots, keeping `W04` `>= 50%` of thickness and preventing `±0.13 mm` laser position error from
  consuming the `0.103 mm` radial ream stock). Never clamp untapped `Ø3.4 mm` clearance-hole parts on bare M3 bolts
  alone before transfer-drilling: orders 3 and 4 carry no plain M3 clamping nuts, `M3x14`/`M3x25` lack stickout for
  nylocs, and M3 screws (`d <= 2.98 mm`) in `Ø3.4 mm` clearance holes allow `0.42–0.53 mm` lateral shift (exceeding
  the `0.21 mm` nominal / `0.08 mm` laser-toleranced radial clearance on RS00 assembly and permanently binding the six
  M3 screws). Instead, always register the bolt circle concentrically using **two opposite `3.4 mm` drill-bit shanks**
  from `hand-tools` in two opposite M3 clearance holes (confirming all six M3 holes align freely) and clamp flat with
  C-clamps from `hand-tools` before drilling:
  for `W06`+`W03`/`W04`/`W07`, insert two opposite `3.4 mm` shanks through the three solid discs and **un-reamed**
  `2.8 mm` `W06`, clamp flat against a sacrificial backing block on the drill-press table using deep-throat (`>= 80 mm`
  throat) C-clamps reaching over the `Ø143.8 mm` wheel rim onto `W06`'s solid `Ø21 mm` center face (or bridging a stiff
  scrap bar across `W07` over `W06`'s center between pilot positions, repositioning once hole #1 is drilled and pinned
  with a `2.8 mm` shank; never clamp unsupported `W03` inside the `Ø26 mm` wheel lightening windows at `R = 21..47 mm`,
  which lie outboard of `W06`'s `R = 16.5 mm` rim over an `8.35 mm` air step), transfer-drill `2.8 mm` straight through
  `W06`'s pilots on a drill press, then pass the `3 F7` chucking reamer through the entire clamped `W06`+`W03`+`W04`+`W07`
  stack in one single pass (cleaning both the discs and any drill scuff in `W06` concentrically). For `L13`+`L14` (after bending `L14` and
  **before** pressing the F626 bearing or bonding neoprene sole `L15`), place **un-reamed** `2.8 mm` `L13` onto the
  **outboard `+X` face** of bare `L14`'s front tab, register concentrically with two opposite `3.4 mm` shanks, mark a
  witness line across `L13`'s rim and `L14`'s top edge, clamp flat with C-clamps over a sacrificial wood/aluminum
  backing block inside the foot U-channel (so the drill press spindle clears `L14`'s rear tab completely),
  transfer-drill `2.8 mm` through `L13`'s pilots, pass the `3 F7` chucking reamer through clamped `L13`+`L14` in one
  single pass, deburr and clean all chips/oil, then move `L13` to the inboard face at assembly in the exact same
  orientation (matching the witness mark, no rotation or flip) so `3 m6 x 16` dowels on `L13`+`L14` and `3 m6 x 26`
  dowels on `W06`+`W03`/`W04`/`W07` slip cleanly through the whole stack.
  **C3 pin-hole gauging and tight-bore fallbacks before orders 3 and 4:**
  - **4 mm leg actuators (`RS02`, `RS03` in order 1; `RS06` in order 2):** gauge all three `4 mm` output pin holes with
    `4.00–4.05 mm` pin gauges (`0.01 mm` steps) before order 4 cuts `L01`, `L02`, `L05`, `L06`, and `L12`. If holes
    gauge `>= 4.05 mm` (`>= 0.038 mm >= 0.030 mm` clearance over max `4 m6` `4.012 mm`), dry-fit all three `4 m6` pins
    through the reamed stack while Loctite 603 cures so wet clearance absorbs the `±0.02 mm` CNC pitch tolerance (3-pin
    single-shear stress stays `<= 105 MPa` across RS02/RS06/RS03, under unhardened ISO 2338's `120 MPa` allowable at
    `SF = 2.0`). If holes gauge `4.03–4.04 mm` (part of RS06's 84% `< 0.03 mm` band and RS03/RS02's 42% band),
    substitute undersized **ISO 2338 `4 h8` (`3.982..4.000 mm`)** slip pins in Loctite 603 (or ground `4 g6`
    `3.988..3.996 mm` precision pins outside ISO 2338), restoring `>= 0.030 mm` wet clearance (`4.030 - 4.000 = 0.030 mm`)
    with zero interference down to `4.000 mm`. If holes gauge `4.00–4.02 mm`, switch that joint's CNC parts via the
    per-joint `locate_*` flags in `cad/c3.py` (`CONFIG = C3Locate(...)`, the single source of truth read by
    `cad/leg.py`, `cad/wheels.py`, and `cad/assembly.py`) to 2-pin
    round+slot before order 4 using **hardened ISO 8734 `4 m6` dowel pins** (`550–650 HV30`, `>= 600 MPa` single-shear
    strength, `300 MPa` allowable at `SF = 2.0`, because 2-pin peak torque on RS03 `60 N·m` -> `181 MPa` shear /
    `140 MPa` bearing and RS06 `36 N·m` -> `138 MPa` / `106 MPa` in `4.064 mm` 6061-T6 `L06` exceeds unhardened ISO
    2338's `120 MPa` allowable; RS02 `17 N·m` -> `65 MPa` / `34 MPa`). When only one of the two RS03 leg joints uses
    locate mode (`locate_hip_pitch != locate_knee`), `cad/leg.py` splits the knee RS03 output adapter into distinct
    Order-4 CNC part `L16` (`L16_L.step`, `L16_R.step`, `L16.pdf`, priced in `bom/items.yaml` alongside `L05`) while
    `L05` serves hip pitch alone; rerun every command in section 1 (`cad.export --files`, `cad.check`, `tools.bom`,
    `tools.fixtures`, `tools.harness`, `tools.arm_poses`, `tools.renders`, and `TK1_REQUIRE_CAD=1 uv run pytest`) and
    include `L16.pdf` in Order 4's JLCCNC `±0.02 mm` precision CNC upload.
  - **3 mm RS00 actuators (`L13`+`L14`, `W06`+`W03`/`W04`/`W07`):** because the RS00 vendor drawing gives `3 mm` with
    **no** hole tolerance (`spec.actuators.RS00.geometry.output_pins.hole_tol is None`), C3 gauges the order-1 RS00's
    output pin holes with `3.00–3.05 mm` pin gauges (`0.01 mm` steps) before orders 3 and 4: keep the three-pin wet-set
    design if diametral clearance over max `3 m6` (`3.008 mm`) is at least `0.03 mm` (hole `>= 3.04 mm`, giving
    `>= 0.032 mm` clearance, recording `hole_tol` in `spec/actuators.py`); if clearance is under `0.03 mm`, set
    `locate_rs00=True` in `cad/c3.py` (`CONFIG = C3Locate(...)`, which switches both `cad/leg.py` and `cad/wheels.py`
    together) and rerun every command in section 1 (`cad.export --files`, `cad.check`, `tools.bom`, `tools.fixtures`,
    `tools.harness`, `tools.arm_poses`, `tools.renders`, and `TK1_REQUIRE_CAD=1 uv run pytest`) so `L13` and `W06` carry
    one `2.8 mm` round pilot, one `3.030 ±0.020 mm` slot, and one `3.20 mm` free hole, dowel
    counts drop to two `3 m6` pins per side carrying 14 N·m peak at 661 N / 93.5 MPa shear `< 120 MPa` ISO 2338
    allowable and 69.4 MPa bearing in 5052-H32 `L14`, and `L14` / `W03`/`W04`/`W07` stay solid in STEP/DXF). On the
    bench in `locate_rs00=True` mode, register on two opposite `3.4 mm` shanks and clamp flat to un-reamed `L13`/`W06`,
    transfer-drill and match-ream hole #1 (`2.8 mm` -> `3 F7`) through the round pilot, **bank the `3.0 mm` transfer
    punch firmly against the far end of the finished `3.030 ±0.020 mm` CNC slot (away from hole #1) before striking to
    spot hole #2 onto the solid sheet/disc (never spin a drill bit or reamer inside the finished `±0.02 mm` CNC slot)**,
    then unclamp and remove `L13`/`W06`, drill `2.8 mm`, ream `3 F7`, and needle-file `0.3 mm` toward hole #1 on `L14`
    or `W03`/`W04`/`W07` alone so the filed slot spans `[-0.15, +0.15] mm` centred on nominal pin #2 matching the CNC
    slot (position #3 stays solid and takes no dowel). A part that still has to be pressed onto its dowels has either
    an under-reamed hole/burr (re-pass the F7 reamer or dress a locating slot's flat walls with a needle file) or a
    pitch mismatch between holes when actuator-hole clearance is too tight (re-reaming cannot shift a hole's centre —
    measure pin-hole clearance and switch to ISO 2338 `4 h8` slip pins or the two-pin round+slot pattern rather than
    force the part against the output bearing).
  Lengths come from the geometry. Never substitute a longer one: it bottoms out and the part will not seat.
- Every actuator housing bolts to aluminum. No plastic is clamped against a robot RobStride actuator anywhere (the temporary printed PA6-CF/PA12 bench output adapters X02/X10/X11 and MJF PA12 neck servo-horn yokes H01/H02 are the only plastic-to-actuator joints).

## 5. Bench fixture (order 1)

X01 is a 6.35 mm 6061 plate that stands in two printed feet (X03) on four M5 x 40 bolts. The RS03 bolts straight
to it. X02 bolts to the output and clamps a 1 x 1/4 in (25.4 x 6.35 mm) flat bar; weights hung on the bar load the actuator with a
known torque (torque = mass x 9.81 x distance from the axis).

The RS02, RS06 and RS00 do not fit X01 directly: the RS02's M3 circle (73 mm) runs 0.5 mm outside X01's 72 mm bore,
so its holes would be open notches. Screw each to its adapter ring first (X09 for the RS02, X07 for the RS06, X08
for the RS00), then bolt the ring to the back of X01 with the same eight M4 flat heads that hold an RS03. On the
RS02, X02 sits on the printed spacer X11; on the RS06, on the spacer X10; on the RS00, X02 bolts to the converter
X12. The bench kit's RS02 goes into a shoulder afterwards. Either way X02 meets the output where it meets
the RS03's, so the bar and weights are unchanged. The screws are listed in `cad/out/fasteners.csv`, and their bench
housing torques are in section 4 (1.2 N·m for the RS03 on X01 and for bolting adapter rings X07, X08 or X09 to X01,
1.0 N·m for the RS06 on X07 and RS02 on X09, and 0.35 N·m for the RS00 on X08).

Set the fixture up for a hold so that nothing tips or falls (the bench-load line of the BOM):

1. Screw both feet X03 to the 600 x 300 mm board through their 6.5 mm holes, four screws, and clamp or screw the
   board to the bench with the fixture at the bench's edge and the bar overhanging it: the axis is only 150 mm above
   the feet, so the weights hang past the edge. Unscrewed, the fixture goes over: the RS03's weights put about
   6.5 N·m about the base edge against 3.9 N·m from everything standing on it.
2. Clamp the bar in X02 at its middle (snug the two M5x12 bar-clamp screws into X02's brass heat-set inserts at most
   1.5 N·m with no Loctite; section 4) and scribe it 200 mm from the axis. The weights hang there on an S-hook:

   | Model | Stall torque | Mass at 200 mm |
   |---|---:|---:|
   | RS03 | 13 N·m | 6.63 kg |
   | RS06 | 8 N·m | 4.08 kg |
   | RS02 | 6 N·m | 3.06 kg |
   | RS00 | 3.6 N·m | 1.83 kg |

   Make each stack on the scale, hook included. C4 passes on the reported torque matching this moment within 10%,
   and 10% of 200 mm is 20 mm, so the scribe line matters.
3. Put the foam block under the bar's tip, 15 mm below it with the bar level. Hang the weights with the bar resting
   on the block. `hold` raises its torque over its first 2 s, lifting the bar to level, and lowers it over its last
   2 s, laying the bar back on the block. A fault or Ctrl-C still lets go at once: the block is what catches that,
   so it is under the tip before every hold.

The proof-load lever X14 is a 60 x 300 mm plate for C4a. It does not bolt straight to the output: the RS03's output
face is 3.85 mm below X01's front face, inside the bore. Two dedicated 64 mm spacer discs of 0.375 in plate — X15
(six 4.8 mm holes on the RS03 pattern) and X16 (six 4.8 mm holes on the RS02 pattern, keeping every laser bridge
`>= 0.76 t` on 0.375 in stock) — go down the bore onto the output as X02 does, and X14 on top of X15 or X16 runs
5.7 mm above X01. X14 carries both six-hole M4 patterns (clocked at exact 30° interleave so its hole-to-hole web stays
`>= 0.50 t`); on the RS02, X14 and X16 sit on top of printed spacer X11. X02 comes off first: X02 and X14 are
alternatives on one output, never fitted together. Each stack has its own screws in `cad/out/fasteners.csv`, longer
than X02's (with no Loctite on the RS02 stack since it clamps printed X11).

In C4a the load is a moment across the axis, which the printed X02 and its bar cannot carry: the 1 x 1/4 in bar would
bend at 117 MPa at 20 N·m and X02's two inserts would see 833 N each. X14 sees 50 MPa at 20 N·m and 99 MPa at
40 N·m. The weight plates are not hung from it. They lie on top of X14 over the 9 mm hole 250 mm from the axis, and
the M8 rod through the hole clamps them to the lever, a fender washer and a nyloc above the stack and the same under
the lever. Hung from a hook the stack is a pendulum at 1 to 1.8 Hz, inside what the soak would drive.

### Bench supply mains side (order 1)

The Mean Well LRS-600-48's terminals are open screws: 1 AC/L, 2 AC/N, 3 FG (earth), 4 to 6 -V, 7 to 9 +V. It never
runs uncovered.

The supply's output trimmer and its LED sit on the same strip, beside pin 9, and C1 trims the supply live six times.
So X13's top wall has a 7 mm hole over the trimmer and a 4 mm one over the LED. Their places are read from the
drawing in Mean Well's datasheet, which does not dimension them: the trimmer 5.1 mm in from the terminal end and
18.8 mm from the case edge beside pin 9, the LED 3.5 mm in and 11.8 mm from that edge. Before X13 is printed, measure
both on the supply itself with calipers. If either is more than 2 mm off, correct `PSU_TRIMMER` or `PSU_LED` in
`cad/bench.py`, rerun `cad.export --files` and print that file. The supply is trimmed only through that hole, with
the cover on, with the insulated trimmer screwdriver from the hand-tools line. Never with a steel screwdriver and
never with the cover off: the mains screws are 70 to 95 mm along the same strip.

Wire it with the parts of the mains kit, cord unplugged:

1. Mount the Schurter DD11.0111.1111 inlet into `X13`'s end wall from outside while `X13`'s back is still open,
   using the two ISO 10642 M3x14 flat heads from outside and the DIN 125 washers and M3 nyloc nuts tightened inside
   `X13` (`cad/out/fasteners.csv`). Fit both PG7 cable glands (3.0 to 6.5 mm clamping range, one per 12 AWG tether
   lead) and their internal locknuts into `X13`'s two 12.8 mm end-wall holes at the same time, leaving their
   compression nuts loose. Fit a T 10 A 5 x 20 mm fuse into the separate Schurter 4301.1405 1-pole Fusedrawer 2 (or
   4301.1407 Extra-Safe; DD11 ships without a drawer), snap the drawer into the inlet, and leave the rocker off. Crimp
   insulated 4.8 mm quick-connect receptacles on 16 AWG mains wire (cut about 120 to 150 mm long so `X13` sits pulled
   back during step 3 without straining the tabs and dresses neatly inside `X13` once closed) and M3.5 (#6) insulated
   fork terminals (at most 9 mm wide, fitting the LRS-600-48's 9.5 mm terminal pitch) on the other ends: brown from
   the DD11 inlet's switched line tab to pin 1, blue from its switched neutral tab to pin 2, green-yellow from its
   earth tab to pin 3. Set the supply's input switch to 115 V.
2. Before bolting the tether to the supply, leave the supply ends bare (an M3.5 terminal, the MINI holder, and the XT90
   housing are all wider than a PG7 gland's 6.5 mm maximum clamping bore) and leave at least 200 mm of bare red 12 AWG
   on the supply side of the 0FHM0002ZXJ MINI fuse holder — Littelfuse ships 0FHM0002ZXJ (and 0FHM0002ZXJM) with two
   pre-cut 94 mm (3.7 in) 12 AWG GXL leads, so always splice a >= 200 mm bare red 12 AWG tail onto its supply-side lead
   and keep the heat-shrunk butt splice outside `X13`'s PG7 gland (so only unspliced ~4.5 mm OD 12 AWG passes through
   PG7, clearing `X13`'s PG7 nut and 60 mm Step-2/3 pullback).
   Meter the tether lead on its own with its
   20 A MINI fuse fitted: red runs to the XT90's positive pin, black to its negative pin, and + to - reads open. Then
   thread each of the tether's two bare 12 AWG leads through its own loose PG7 gland (nut, seal, and body) already
   fitted in `X13` (leaving slack so `X13` stays pulled back for step 3), crimp M3.5 (#6) ring or fork terminals (at
   most 9 mm wide) onto the supply ends after threading, and bolt red to +V (pins 7 to 9) and black to -V (pins 4 to 6).
3. Before sliding X13 on (while pins 1 to 9 are still reachable), check by meter with the cord plugged into the inlet
   only (wall plug unplugged): first short the meter probes together and zero the lead resistance with REL (or note the
   shorted-lead reading `R_leads` and subtract it; two-wire leads alone read 0.1 to 0.3 ohm), then confirm the cord's
   earth pin to pin 3 and the supply's case are at most 0.2 ohm above the probe-lead null (matching a 0.1 ohm-resolution
   DMM's 1-digit uncertainty on a <= 0.1 ohm bond); line pin to pin 1 open with the rocker off and under 1 ohm with the
   rocker on through the T 10 A fuse; neutral pin to pin 2 open with the rocker off and under 1 ohm with the rocker on;
   line and neutral pins open to the case with the rocker on; and red/+V to the XT90's positive pin and black/-V to its
   negative pin under 0.5 ohm (with the tether's 20 A MINI fuse fitted; once bolted to the supply, + to - at the XT90
   reads the supply's internal output bleed and capacitors, not open). Switch the rocker back off.
4. Slide X13 over the terminal end while feeding the tether slack back out through both PG7 glands and guiding the mains
   leads clear of the walls, fix X13 with the four M4 screws `cad/out/fasteners.csv` lists into the supply's side
   holes, and tighten both PG7 glands on their tether leads so a tug on the tether does not reach the terminals.
   Re-verify by meter, cord unplugged from the wall: short the probes to zero/null lead resistance (REL or subtract
   `R_leads`) first, then confirm the earth pin to the supply's case is at most 0.2 ohm above the probe-lead null, and
   line and neutral pins read open to the case with the rocker on (confirming no wire was pinched under X13). Switch the
   rocker off. Only then plug the cord in, switch on, and confirm +48.0 V DC with the right polarity at the tether's
   XT90 before plugging it into the fuse lead (C1).

The inlet is the limit on this supply, not the fuse. At its full 600 W the supply draws up to 12 A at 115 V (no
power factor correction, datasheet), and the C14 inlet is rated 10 A, about 480 W out. A T 10 A time-lag fuse must
carry 15 A for 30 minutes (Littelfuse 215 series), so at 12 A it never opens: it protects against a fault, not
against a long session near full load. The bench never comes near that (C4's hold draws a small part of 600 W). C7
logs the top half's real draw: if its mean passes 400 W, change the inlet for a C20 before running long tethered
sessions. No part changes now.

## 6. Assembly

Build each limb from its far end inward. Before any actuator goes into a part, it has passed C3 (section 8), has
its CAN ID set, and has the joint code written on its housing. C4 runs on the models X01 holds. In order 1 that
is the RS02 and the legs' spare RS03, both inside their return windows, so the RS03 model is fitted from the bench
and the policy retrained (`docs/software.md`) long before the legs are ordered. The RS00 and one RS06 run C4 on
their adapter rings (section 5) when order 2 arrives. The EL05's output sits flush with its mounting face, so no
bench adapter holds it against a load: C3 fits its friction and inertia with the output free, and C7b checks its
torque scale in the arm.

The order is the build order: the top module and its stand, then the arms and head, then a lower module to move
it. The legs' steps come last.

### The stand (S01, S02)

S01 and S02 bolt to the ends of the T-slot column with one M8 screw each, squared by four cast corner brackets
(Misumi HBLFSSW8-SET), two at each end on opposite faces. Slide the bracket T-nuts into the column's slots from its
ends before fitting the plates. File the 2 mm locating tab off each bracket's plate leg so it sits flat, then bolt
the plate legs with the countersunk M8 flat heads `cad/out/fasteners.csv` lists: down through S01's top face, flush
with the waist, and up through S02, flush with its underside, which lies on the board. Every M8 of the stand takes 12 N·m (section 4). S02 bolts down to the base board, a 2 x 2 ft panel of 23/32 in plywood: with S02 centred on it as a template, drill the 16 mm centre hole (it clears the column screw's head) and S02's four 6.6 mm holes, countersink those four from below by hand, and fit the M6 flat heads `cad/out/fasteners.csv` lists up from under the board, with nyloc nuts on washers on S02. The board's edges, not S02's, are the tip edge: bolted down, the top half stands a 30 N push at the shoulder, where S02 alone tipped at 15 to 22 N (R3-ST-6). Never stand the top half on S02 without the board. S01's top face is the waist: its four clinch nuts take the torso's tabs.
Stand it beside a table 0.5 to 0.6 m high, a coffee table or a child's table, with S01's front edge about 15 cm
from the table's edge. The board then reaches 10 cm under the table, so pick a table whose legs or skirt leave 61 cm
clear at that edge. If none does, cut the board's front edge back to 205 mm from its centre: flush with the table's
edge it still stands a 35 N push at the shoulder, against 55 N uncut.

### Torso (P04, T01 to T06) on the stand

![Torso](img/torso.png)

1. Build the IMU carrier T07 on the bench: it holds both boards of the IMU bridge, and it is the printed block
   that C3b's trial fit proved against the BNO085.
   Lay the BNO085 breakout face down over T07's pocket and fix it with the four M2.5 screws `cad/out/fasteners.csv`
   lists: they cut their own thread in the printed pilot holes, so turn them in by hand until snug, with no
   threadlocker and no torque driver. The carrier holds the board with its long side fore and aft, so only two ways
   fit, half a turn apart. `imu_mount` in `config/robot.yaml` assumes the X arrow printed on the board's component
   side points to the robot's front: before turning the board over, mark its back at the end the arrow points to,
   and put that end toward the front. If C3b found the arrow along the board's short side, fit it either way and
   correct `imu_mount` at C6a, which checks the signs. Lay the ESP32-C3 SuperMini in the second pocket, USB socket
   toward the front, under a cable tie, with C3b's four leads to the BNO085 and its pull-ups and capacitors still on.
   T07 goes on the battery tray in step 3.
2. Bolt the dump resistor (Arcol HS100) to the right side pan's inner face over the four M3 holes above the compute
   tray, fins inward, on a thin even coat of thermal paste, with the screws `cad/out/fasteners.csv` lists for it.
   The pan is its heat sink. Strap both ST-22 cutoffs to its body, cutoff 1 for the bridge and cutoff 2 for the stop loop,
   with stainless steel cable ties over thermal paste, never nylon ties or tape alone, and put the 3 A fuse holder in its lead. Then stand the two side pans (T01) on S01 and fix their four
   tabs with the M4 tab screws `cad/out/fasteners.csv` lists for S01: start all four by hand, then 1.5 N·m each,
   with Loctite 222, never 243 (section 4). Each lower module's top plate is a different thickness, so each has its
   own length; a screw from another module either misses the nut's thread or bottoms out.
3. Build the trays on the bench, then slide each in from the front and bolt it to the side pans:
   battery tray P04 (where the packs will stand on edge, strapped, on the 0.5 mm adhesive felt laid on the floor under
   each pack once the strap slots' edges are deburred, so no pouch rests on a cut edge, a pack alarm on each balance lead: the packs go in only at C7; and T07 on the tray's free end
   on the robot's right, outside the packs, with its two M3 screws down into P04's clinch nuts; on the left end the
   pack fuse: cut 35 mm of the DIN rail centred on one 15 mm slot (spanning both flanking 10 mm solid webs), drill two
   4.5 mm holes 25 mm apart through the centres of those two solid webs with the hand-tools 4.5 mm bit, bolt it across
   the tray to P04's two M4 clinch
   nuts with the screws `cad/out/fasteners.csv` lists for it (start by hand, 1.5 N·m, Loctite 222, never 243; section 4), snap the Class T block on with its lugs front and
   back, close an end clamp against each side, and snap its cover, LFT30060FBC, over both lugs once their leads are
   in: with T04 in place, a 2 mm hex key slides between the cover's top and whatever is above it, or the cover is
   too tall for the CAD's 10.6 mm over the bare block and `FUSE_BLOCK` in `cad/torso.py` takes the measured height), power tray T04 (power board on 6 mm unthreaded nylon spacers with nylon through-bolts and nuts, CAN hub, the
   24 V to 12 V converter, and the servo feed's 5 A fuse holder lying beside the CAN hub at the open front, where
   the fuse can be changed, tied to the hub's leads), compute tray T05 (mini PC, USB hub, RC receiver and RC relay,
   servo adapter). The 12 V to 5 V converter and the phone's USB-C PD module lie on T05 against the mini PC's right
   side, front and rear: each of the PC's two straps comes down over one of them into its slot. The speakerphone
   lies on the mini PC under the same two straps.
   Two bare boards stand on 50 x 70 mm perfboard carriers, on the 6 mm M3 unthreaded nylon spacers and nylon
   through-bolts with nuts `cad/out/fasteners.csv` lists.
   The servo converter (RSDW60G-12): solder it into a carrier with its length along the board's, and a 2-way
   terminal block at each end, input at the +Vin and -Vin pins and output at +Vout and -Vout, each joined to its
   pins with 18 AWG wire on the solder side; leave the remote and trim pins open. Open four grid holes 24 by 16
   steps apart (60.96 x 40.64 mm) to 3.2 mm, and stand the carrier on the back panel T06's four M3 holes between
   the power and compute trays, inside, before T06 goes on. The stop delay relay (FRM01): open four holes 35 x 37 mm
   apart in the second carrier, for the left side pan's four spare M3 holes above the compute tray, and four more
   to the module's own holes as measured at C1; mount the carrier on left T01 with its 6 mm unthreaded nylon spacers
   and M3x16 nylon pan-head bolts oriented with the pan heads on the carrier's inner face and the nylon nuts outside
   T01 (keeping the tails and nuts clear of the FRM01 underside inside the 6 mm spacer gap while clearing the arm
   outside), then stand the FRM01 module on the carrier's inner face on its own 6 mm spacers.
4. Fit the top plate T02, with the neck pan servo hanging under it, on the side pans' top flanges. Then both lift
   points, now, before the shoulders: an M8 hex head screw up from below on a washer, through the T01 top flange
   and T02, into a DIN 582 eye nut seated on T02. Turn each eye so its ring lies across the robot, hold the eye
   nut, and tighten the screw from below with the 1/4 in. drive click torque wrench and 13 mm socket to 12 N·m with Loctite 243. Draw a paint line across
   each eye nut and T02. The lengths are in `cad/out/fasteners.csv`.
5. Only then bolt the shoulder doubler (T03) and the RS02 shoulder pitch housing to each side pan from inside, nine
   M3 flat heads through T01 and T03. Once the housing is in, its crown is 0.7 mm under the lift screw's head and
   no socket reaches that screw again. The nine screws allow nine positions: on the left pan, turn the housing so the
   side of its rear cover that carries the socket points down and 34 degrees to the rear, 213.9 degrees round from
   straight up going by the front; on the right pan (same right-handed RS02 facing outward), turn it to 186.1 degrees
   (6 degrees to the rear of straight down) so its nine asymmetric bolts align with T01_R and T03_R while keeping the
   plug clear of T06 and the dump resistor. That keeps both plugs and their leads away from T02, T06, and the head, and
   matches the bolt patterns T01, T03 and the arm's A01 are cut for. Before order 2, look at the order-1 RS02's rear
   cover and write down which side takes the plug: the vendor model shows the same small features twice, half a turn
   apart.
6. Fit the back panel T06 with its e-stop, XT90-S key socket and the antenna grommet.

### Arm (A01 to A11) and gripper, twice

![Arm](img/arm.png)

1. Print the SO-101 follower gripper body, moving jaw and wrist camera mount, and leave the gripper's STS3215 out
   until step 2 is bolted up.
2. Bolt A07 to the wrist roll EL05 output first (six small-head M4x8 screws, dk 5.5 mm, sorted to 8.0 mm or longer, at 0.35 N·m): once the SO-101
   body is fitted it covers all six M4 counterbores. Then bolt the empty SO-101 follower gripper body to A07's four M3
   tapped holes from inside the servo bay (four M3x6 screws, snug with no Loctite on the printed flange; the M3 holes sit 15 degrees off the six M4 holes on
   purpose), and finally assemble the STS3215, moving jaw, wrist camera mount and camera onto the gripper body as the
   SO-ARM100 instructions describe.
3. Hang the wrist roll EL05 under the forearm shelf (A05) on its 4 rear M3 screws.
4. The elbow RS00 bolts to A03. Set its 2 dowels, with retaining compound, into the RS00 output, in the two holes that meet A11's round
   hole and its slot, slide A11 over them, then bolt the forearm through A11 to the output. The third pin hole stays
   empty.
5. The arm yaw EL05 hangs under the A02 shelf on its rear screws. A03 bolts to its output (six M4x8 socket heads, sorted to 8.0 mm or longer, at 0.35 N·m).
6. Set 2 dowels, with retaining compound, into the shoulder roll RS02 output, in the holes that meet A02's round hole and its slot, and
   slide A02 over them, its arm yaw EL05 already on the shelf, then bolt it down. The RS02 housing sits in the A01 ring.
7. Fit A01 to the shoulder pitch output first (six M4x16 flat heads at 1.8 N·m, no dowels on this joint), then the roll housing.
8. **Zero.** The arms have no zero pins. At C5a the top half is on its stand; on legs it hangs in the hoist. Either
   way, with the arm hanging free, first set the digital angle gauge to zero on T01's vertical web (relative mode),
   so any tilt of the torso, on the stand or in the harness, drops out. Then read flat faces against it: shoulder pitch when A01's side plate reads zero,
   shoulder roll when A02's plate reads zero, elbow when the forearm (A05) reads zero, arm yaw when A03's
   side plate is parallel to the torso side pan (equal caliper readings front and back), wrist roll when
   the gripper's fixed jaw faces forward. Run `sysid.bench zero --channel <bus> --joint <code>` at each, then power-cycle. It prints the angle it read before and the 0 it read back; a line starting `FAILED` means the zero did not take: run it again, and stop if it fails twice.
9. Before first power, move every joint by hand through its range, one at a time and then the shoulder and elbow
   together. Nothing may pull a cable or touch. The gripper's servo lead and the wrist camera's USB lead follow the
   trunk tap by tap (`docs/harness.md`): each needs its own loop at every joint, and the servo plug has no latch.

### Head (H01, H02)

![Head](img/head.png)

The pan servo hangs under the top plate T02 on four M2 screws through 4 mm aluminum spacers. Deburr T02's 19.8 mm
laser-cut centre bore first and leave the four M2 pan screws snug-loose; drop H01's 18.8 mm stepped lower boss through
the bore onto the pan horn and bolt it down with its four M3 screws (before the tilt servo goes in, as the tilt servo
covers the screw wells), slip three temporary 0.4 mm paper or feeler strips into the 0.50 mm radial bore gap to centre
the pan servo while tightening the four M2 screws, then remove the strips and swing H01 through ±1.2 rad to verify free
travel. Fit the tilt servo into H01's cheeks. The head shell H02 is a yoke
on the tilt servo's two horns, with the RealSense on the upper rib and the stereo camera board on the lower one, its
lenses centred in the 80 mm lower opening of H02's merged front camera window.

Slide the RealSense straight in from the front into its pitched pocket against the 3.7 mm upper rib. It takes two
M3x6 socket heads on DIN 125 M3 washers (sorted with calipers to 6.0 mm or longer) from behind the rib at 0.35 N·m on
the low-range driver (capped below Intel's 0.4 N·m aluminum-bracket max so MJF PA12 bearing stays at 19.8 MPa dry /
28.3 MPa at K = 0.14): pass a 75 mm (or 89 mm)
long-reach 1/4 in. hex 2.5 mm power bit (>= 42 mm bare stickout past the bit holder; standard 1 in. and 50 mm bits
bottom the driver sleeve on H02's roof before engaging the sockets) straight through the two pitched 8 mm roof ports
behind the rib, and feed the straight USB-C USB 3 cable out through H02's pitched side relief window. Intel allows
3 mm of screw in the camera and the 3.7 mm rib leaves 3.2 mm under the 0.5 mm pocket plus the 0.5 mm DIN 125 washer
(3.7 mm total stack), so sorted M3x6 screws enter 2.30 mm nominal (<= 2.74 mm worst-case at +js15, MJF, and washer
tolerances, >= 2.20 full pitches engaged at -MJF and -washer tolerances); never fit a longer screw or omit the washers.

The phone frame is printed on top of H02, with a 9.55 mm X-slot sized for the 8.25 mm iPhone 16 Pro plus 0.5 mm
adhesive felt on both front and back lips (0.30 mm nominal total clearance). Press two M3 heat-set inserts into its
open end, on the robot's left, and stick 0.5 mm felt on both lips. Slide the iPhone in screen forward, USB-C end first
toward the open end, and close it with H04, its slot over the USB-C port (snug the two M3x8 screws on DIN 125 M3
washers into H02's brass heat-set inserts at most 0.35 N·m with no Loctite; section 4). The 1 m charging cable runs down the back of
the neck to the 12 V to
USB-C PD module on the compute tray, with enough slack for full pan and tilt. The module takes its 12 V from the
24 V to 12 V converter's output, the mini PC's rail, through its own 3 A fuse, never from the servo converter:
20 W more on that 5 A rail would fold the servo bus when both grippers squeeze.

### Changing the lower module

Power off and pull the XT90-S key. Support the top module, unplug the two leg-trunk connectors under the battery
tray if a legged or wheeled module is fitted, take out the four tab screws, and lift the top module off. The front
two come out from the front. Reach the rear two from behind, through the open slot under the battery tray, with a
3 mm L-key, short leg down into the screw: on legs the hip yaw actuators block them from the front. Set the top
module on the other module's top plate and reverse: that module's own four tab screws from `cad/out/fasteners.csv`,
started by hand, 1.5 N·m, a fresh drop of Loctite 222, never 243. Then set `lower:` in `config/robot.yaml` to the module you fitted
(`legs`, `wheels` or `stand`; the file ships with `stand`). The daemon never assumes a module. With the stop in, motor
power is off and no actuator answers, so that line is all it has to go on, and without it the start is refused. With
motor power on (or when the power board gives no status) and `legs` or `wheels` set, it also reads which actuators
answer and refuses to start if they are another module's or silent, which catches a wrong setting or a loose trunk. Set
to `stand` with motor power on (or board status unknown), the daemon still sends two `GET_ID` probes per leg bus (one
leg ID and one wheel ID, four total) and refuses to start if fitted, powered legs or wheels answer (so neither can hang
limp and unreported); with motor power known to be off it skips those probes and trusts `lower: stand`, and once running
on `stand` it never drives the leg buses. Changing `lower:`
between `stand` (20 A) and `legs` or `wheels` (40 A) also changes the power board's branch overcurrent trip (`0x8001`).
While `TRIP_NEEDS_KEY_CYCLE` is `True` (section 12), always perform the key cycle unconditionally after every `lower:`
change between `stand` and `legs` or `wheels`: start the daemon on the new module (so it writes `0x8001` and records the
pending cycle in `/var/lib/tk1/key-cycle-owed`), stop the daemon, shut the mini PC down, pull the XT90-S key for 5 s,
put it back (toggle channel 5 STOP then RUN if C1 found the RC relay boot-protected), run
`sysid.bench power-key-cycled --channel can4` to verify `0x8003`/`0x8001` and clear the pending record, restart the
daemon, and verify `power_board.key_cycle_owed` in `status` reads `null` (meaning no write is pending in the record;
`null` alone is not proof a key cycle occurred) before standing or moving. Without that cycle, switching `stand`
to `legs` or `wheels` can leave the 20 A stand trip active across 22 actuators (cutting all four branches with no
damping mid-stride) and switching back to `stand` can leave 40 A active on the top half.

### Wheeled base (W01 to W07)

1. Bolt each RS00 to its mount W05 through the web, six M3 flat heads, output facing out. The output boss passes
   the web's bore.
2. Concentrically register the three solid laser-cut wheel discs (inner flange W03, core W04, outer flange W07; dowel
   holes omitted from the DXFs) onto the **un-reamed** `2.8 mm` CNC hub W06 using two opposite `3.4 mm` drill-bit shanks
   in two opposite M3 clearance holes (never bare M3 bolts alone) and clamp flat against a sacrificial backing block
   using deep-throat (`>= 80 mm` throat) C-clamps reaching over the `Ø143.8 mm` rim onto W06's solid `Ø21 mm` center (or
   bridging a stiff scrap bar across W07 over W06's center, repositioning once hole #1 is pinned with a `2.8 mm` shank;
   never clamp unsupported W03 inside the `Ø26 mm` lightening windows over air). Transfer-drill `2.8 mm` straight
   through W06's pilots on a drill press, then pass the `3 F7` chucking reamer through the entire clamped
   W06+W03+W04+W07 stack in one single pass (never pre-ream W06 before drilling; if C3 selected the `locate_rs00=True`
   fallback, match-ream hole #1, bank the `3.0 mm` transfer punch firmly against the far end of W06's CNC slot away from
   hole #1 before striking to spot hole #2, and drill/ream/file `0.3 mm` toward hole #1 on the discs alone off W06 to
   match the centred `[-0.15, +0.15] mm` slot). Set three
   `3 m6 x 26` dowels with retaining compound (Loctite 603) into each RS00 output (or two pins in round+slot if C3 found
   RS00 output pin-hole clearance under `0.03 mm`), slide W06 and all three wheel discs (W03, W04, W07) over the dowels
   so the pins carry the full 14 N·m peak wheel torque, and clamp the stack to the RS00 output with the six M3x25 socket
   heads on DIN 125 washers `cad/out/fasteners.csv` lists (sorted with calipers to 25.0 mm or longer, 0.4 N·m with
   Loctite 243). Roll the O-ring tyre into the groove.
3. Bolt both mounts to the chassis plate W01 with the M5x14 socket heads on DIN 125 washers at 2.0 N·m (section 4). Bolt W01 and W02 to the 539 mm column ends with their two
   M8 socket heads, and square both plates with the four corner brackets (Misumi HBLFSSW8-SET, locating tabs filed off
   the plate legs): unlike the stand's countersunk flat heads, W01 and W02 use plain 9.0 mm clearance holes taking the
   M8x30 button-head through-bolts, DIN 125 washers and M8 nyloc nuts `cad/out/fasteners.csv` lists.
4. Screw the two 29 mm ball casters directly under W01, front and back. W01's underside sits 30 mm above the floor, so
   each 29 mm caster ball sits 1 mm off the floor unshimmed while the wheels stand on it: the wheels carry the robot,
   and a caster only takes weight as it leans. Do not add shims expecting to raise the ball — a shim between W01 and a
   caster lowers the ball toward the floor (only shim if fitting a shorter replacement caster, and check caster load
   rating before order 3 per `docs/plan.md`).
5. Wheel CAN ids: the left wheel is 19 on the left leg bus, the right wheel 29 on the right leg bus. Its trunk
   plugs into the leg-trunk connectors.

### Legs (fitted last)

The leg steps below assume the top module sits on the pelvis plate P02 instead of the stand: bolt both RS02 hip
yaw housings (LL1, RL1) up under P02, 9 M3 flat heads each, hang each leg from its hip yaw output, then set the top
module on P02 as on the stand.

### Leg (L01 to L15), twice

![Leg](img/leg.png)

The leg is plate yokes around the actuators. The two RS03 housings of hip pitch and knee bolt to one
thigh plate (L03), which is also their heat sink. Each pitch joint is driven on one side and carried on a
626 bearing and an M6 axle on the other, so the actuator output carries torque and the bearing carries
the side load.

1. **Foot (drill/ream before bearing and sole).** With bent L14 still bare (before pressing the F626 bearing or bonding
   sole L15, keeping chips and cutting oil off both), place the **un-reamed** `2.8 mm` CNC adapter L13 onto the
   **outboard `+X` face** of L14's front tab, register concentrically with two opposite `3.4 mm` drill-bit shanks in two
   opposite M3 clearance holes (never bare M3 bolts alone), mark a witness line across L13's rim and L14's top edge, and
   clamp flat with C-clamps over a sacrificial backing block inside the foot U-channel (so the drill press spindle
   clears L14's rear tab). Transfer-drill `2.8 mm` through L13's pilots and pass the `3 F7` chucking reamer through the
   clamped L13+L14 stack in one single pass (never pre-ream L13 first; if C3 selected the `locate_rs00=True` fallback,
   match-ream hole #1, bank the `3.0 mm` transfer punch firmly against the far end of L13's CNC slot away from hole #1
   before striking to spot hole #2, and drill/ream/file `0.3 mm` toward hole #1 on L14 alone off L13 to match the
   centred `[-0.15, +0.15] mm` slot). Unclamp, deburr, and clean all chips and cutting oil. Then press the F626 flanged
   bearing into the rear tab from behind, and bond the neoprene sole (L15) to the foot (L14) with contact cement.
2. **Ankle block.** Bolt the RS00 (ankle roll, LL6) to the front plate L10 with 6 M3 flat heads (0.6 N·m). Bolt the
   RS06 (ankle pitch, LL5) to the drive side L08 with 8 M3 flat heads (1.0 N·m). Join L08, L09, L10 and L11 with
   the 8 flat heads `cad/out/fasteners.csv` lists for the ankle block sides, M3x10 at 1.0 N·m (Loctite 243), into the edge-tapped holes of
   L10 and L11: those hold 7.5 mm of full thread, and an M3x12 jams in the tap's incomplete thread before it clamps.
3. **Ankle roll.** Move match-reamed L13 from Step 1 to the inboard face of L14's front tab in the exact same
   orientation (matching the witness mark, no flip or rotation). Set 3 dowels (`3 m6 x 16`, or 2 pins if C3 selected
   the `locate_rs00=True` round+slot fallback), with retaining compound (Loctite 603), into the RS00 output, slide L13
   and the foot's front tab over the dowels so the pins carry the full 14 N·m peak ankle-roll torque, and clamp with 6
   M3 socket heads (0.4 N·m). At the rear, an M6 x 16 axle (4 N·m) with two 6 x 12 x 1.0 mm shims (one each side of the
   F626 bearing) passes into L11.
4. **Shin.** Fit L12 to the RS06 output with dowels, then the shin drive plate L06. Build the idler plate
   L07 with two 626 bearings and join the plates on three 70 mm standoffs (M4x12 flat heads at 2.2 N·m, Loctite 243). The ankle pitch idler axle goes
   into L09.
5. **Thigh.** Bolt both RS03 housings (hip pitch LL3, knee LL4) to L03 with 16 M4 flat heads (2.2 N·m). Join L03 and
   L04 on four 60 mm standoffs (M4x12 flat heads at 2.2 N·m, Loctite 243). The knee output drives L05 and the shin's top (clamped with the six M4x12 socket heads
   on DIN 125 washers `cad/out/fasteners.csv` lists), the knee idler axle threads into L04.
6. **Hip.** Bolt the RS03 hip roll (LL2) into the L01 ring. Fit L02 (hip yoke) to the hip roll output with
   dowels and 6 M4 socket heads through its wall. Hang the thigh in the yoke: the hip pitch output drives
   L05 and the yoke's drive arm (clamped with the six M4x12 socket heads on DIN 125 washers `cad/out/fasteners.csv`
   lists), the 626 in the idler arm rides an M6 axle threaded into L04.
7. **Zero.** For each joint, slide a 4 mm pin through its zero holes (hip yaw, hip pitch, knee, ankle
   pitch, ankle roll), then run `sysid.bench zero --channel <bus> --joint <code>` for that joint. Hip roll is zeroed with the printed
   gauge X06 standing on the yoke wall. `cad.check` proves every zero-pin path is open in the CAD.
   `zero` also switches the actuator to report positions in -pi to pi and saves both. The factory setting
   reports 0 to 2 pi, so a joint resting at -0.2 rad would read 6.1 and the robot would refuse to stand.
   Power-cycle afterwards and check that `status` shows every joint near zero.
8. Move every joint by hand through its range. Nothing may pull a cable or touch.

## 7. Wiring

![Wiring](img/wiring.svg)

- RobStride actuators have one connector set each and nothing passes through them, so each limb is a trunk
  with a tap at every actuator. Cut list, plugs and splices: `docs/harness.md`. Before the trunks are cut, solder
  one 14 AWG lead into an XT30(2+2) cup (the bench actuator's power lead at C3 is that joint): if the strands do not
  seat, cut the trunks in 16 AWG, which carries the XT30's 15 A (review 2026-12-01, TKP-9). The RS02, RS06, RS00 and EL05
  take an XT30(2+2). The RS03 takes an XT30 for power and a separate GH1.25 2-pin plug for CAN. The last tap
  of each limb carries a 120 ohm resistor across CAN H and L.
- Set the 120 ohm DIP switch on for every CAN hub channel and on the power board. On the board it is the switch
  marked `120R`, not its neighbour `BOOT` (the board's two mode DIP switches are silk-screened `SEQ0` and `SEQ1`,
  kept at `00`, and switched only with the board powered off); on the hub, each channel's 120 ohm switch, and any
  switch marked BOOT stays off: a device left in its bootloader has no CAN. Check each bus unpowered: H to L reads
  about 60 ohm with both ends terminated, 120 ohm with one.
- Two stop paths. Software, fail-safe: the emergency stop's first NC contact goes to the IMU bridge (GPIO 4 and
  GND). A press or a broken wire opens the loop and the robot damps at once. The dump resistor's first 100 C
  thermal cutoff (cutoff 1), strapped to its body, has its own bridge input, GPIO 6 and GND, sent as packet flag
  0x04. Each of the two inputs has a 3.3 kohm pull-up to 3V3 and 100 nF to GND soldered on the bridge, about 1 mA
  through its contact, and the bridge changes either flag only after 3 samples in a row. Cutoff 1 counts as open
  once 10 packets in a row, 50 ms, say so: the daemon then trips with the reason `dump resistor hot` and damps, with
  motor power still on, so held arms come down on damping. It switches motor power off at the power board 2 s
  later if the cutoff still reads open, and again every 2 s while the board still reports power on; `status` shows
  `resistor_hot`, and `stand` and `power-clear` are refused while it stays hot. Cut in the same instant, arms held
  level fell at 3 m/s. Hardware, delayed and also fail-safe: an off-delay
  timer relay, powered from the power board's 5 V output and set to 0.3 s, stays energized while the robot may run.
  Its trigger is 5 V through the e-stop's second NC contact, the resistor's second 100 C cutoff (cutoff 2) and the RC relay's
  COM and NO, in series. Its NC output goes to the board's e-stop terminal, which cuts motor power while closed. A
  press or an RC stop drops the trigger and opens a bridge input together, so the joints damp first and motor power
  is cut 0.3 s later. A hot resistor does that only if cutoff 1 opens first: the two are the same 100 C part,
  plus or minus 5 C (ATC Semitec's listing), on one body, so in an overheat either can open first, and when
  cutoff 2 does, motor power is cut 0.3 s later with no damping and arms held out fall as they do when the key is
  pulled. A lower-temperature cutoff 1 would always damp first: the owner's decision (Neon review 2026-12-02, C7). Losing the relay's 5 V, or a broken trigger
  wire, closes the NC at once and cuts. The daemon compares the two paths: if the stop reads pressed and motor power
  is still on 0.6 s later, `status` shows `wiring_fault` and `stand` is refused until the daemon restarts.
- The timer relay is an FRM01 module, the 5 V version: supply on DC+ and DC-, the trigger loop on CH1 with a
  3.3 kohm pull-down resistor from CH1 to DC- (so an open stop loop never floats high), and the relay's COM and NC
  to the board's e-stop terminal. Set it to function 10 with T1 = 0.3 s, keyed in as digits.
  Function 10 is the one mode that suits: the relay is on while CH1 is high and T1 runs only from the moment CH1
  falls. The module's other triggered modes are one-shots timed from the rising edge, which would cut motor power
  0.3 s after every start. Sellers' descriptions of function 10 disagree, so C1 stage 3 proves the mode on the
  bench before the relay is wired in, and measures the delay: it must be 0.25 to 0.45 s, under the 0.6 s
  cross-check, or every stop latches a false `wiring_fault`.
- Grounds. In the robot, leave the CAN hub's GND pins open: the hub's reference is the pack negative, through the
  24 V to 12 V converter, the PC and USB. That path needs a non-isolated converter, one negative for its input and
  output (the buck line asks for one and its arrival check meters it), and a hub whose CAN side shares its USB
  ground, which C1 records. If C1 found the hub's CAN side isolated, open pins would leave every transceiver
  floating: wire each used channel's GND pin to the negative of the board's 5 V output in the robot too, as on the
  bench. C5 checks it before first power: under 1 ohm from the 24 V to 12 V converter's output negative (and mini PC
  USB ground) to the board's BAT-, and for a non-isolated hub (with the USB plugged in and hub GND pins open) under
  1 ohm from a hub GND pin to the board's BAT- (for an isolated hub, each wired channel's GND jumper under 1 ohm to
  BAT-). The receiver's
  channel 5 lead takes its ground to the bridge with its signal, which C3b's divider needs; with the converter
  joining the two grounds already, that wire is a second path between the board's 5 V negative and the PC's ground,
  and C6 measures what runs in it at first power, C7 again with every camera streaming (Neon review 2026-12-02, M15). On the bench there is no converter (the PC runs from its own adapter and the supply's output
  floats), so wire the hub's GND pin on can4 to the negative of the board's 5 V output, and on can0 to the
  actuator's supply negative. C1 stage 1 records by ohmmeter whether the hub's CAN side is isolated from its USB
  ground, and that the board's BAT-, 24 V and 5 V negatives are one.
- The structure floats. No aluminium part carries current and nothing bonds the structure to the pack negative: the
  power board stands on 6 mm unthreaded nylon spacers, the dump resistor's element is insulated from its housing, and every lead
  is a pair. The reason is what each choice makes of the likeliest fault, a positive lead worn through on a plate
  where a trunk flexes at a joint. Bonded to the negative, that first fault is a dead short across packs that can
  drive 2.2 kA: it arcs at the chafe until a fuse opens and returns through whatever metal lies between, the
  actuators' output bearings included. Floating, the same fault moves no current and damages nothing, and it takes
  a second one, a negative lead on the structure, to make the short. The price is that the first fault is silent,
  so it is looked for. Before the packs go in at C7, after any harness work, and whenever a lead has been pinched:
  key out, the fuses fitted, the XT60 left mated in the board and every limb trunk unplugged at the power board,
  meter the fuse lead's pack-side XT90, its + and - pins, to P04 and to T01: the key breaks only the + side, so
  its - pin reads the whole negative, the board's BAT- and the servo converter's tee included. Then the key socket's
  board-side pin, its one + contact, which reads the lead to the board, the servo feed's fuse holder and the board's
  BAT+, and each trunk plug's + and - pins, to T01. Every reading is over 1 Mohm. A lower one is a lead on the
  structure, or a metal-cased part resting on it: the shell of a USB hub or a camera is at pack negative through USB, so a
  metal-cased one gets Kapton tape under it. Find the path before the key goes in. One fact is still missing:
  whether a RobStride housing is connected to its supply negative inside. C3 meters it on each order-1 actuator and
  the email asks. If the housings are bonded, the structure sits at pack negative through every actuator whatever
  is written here: the check is then the + readings only, and the branch overcurrent setting below is what ends a
  chafed positive lead.
- The board's branch overcurrent trip (parameter 0x8001) ships at 80 A, over 14 AWG trunks and XT30 plugs good for
  about 15 A. A trunk shorting through 1 ohm at a joint draws 48 A: under that trip and under the 50 A pack fuse,
  2.3 kW at the fault, and nothing opens. The settings are 20 A on the stand and 40 A on legs, until C9's
  `power-log` gives the legs' real peak (`lowlevel/safety.py`). The board's manual calls 0x8001 the total over all four
  branches ("Total Branch Circuit Overcurrent Protection Point"), so read both settings as totals until the board shows
  otherwise, and a trip latches all four branches off with no damping. Record `power-log`'s peak current beside C4's
  hold and through C7's 30-minute run; if the stand's peak passes 10 A, raise the stand's setting in
  `lowlevel/safety.py` to 30 A before a model drives it (review 2026-12-01, TKP-7). The daemon writes the one for the body it found at
  every start, and again when the board restarts, and reads what the board held first; `sysid.bench power-setup`
  writes the stand's 20 A. Whether parameter writes act at once or only after a key cycle comes from C1's clamp test (0x8003),
  assumed to apply to 0x8001 only with persistent 10 A retention until RobStride says otherwise or C1's >10 A branch-load
  check proves 0x8001 directly (mandatory before any pack session if 0x8001 reads back 80 A after a key cycle without
  RobStride's written confirmation); C1's `power-overcurrent-test` with `power-read-clamp` shows only whether the board
  stores and keeps 0x8001 across a key cycle, not when the trip takes effect. While `TRIP_NEEDS_KEY_CYCLE` is `True`,
  first boot from factory 80 A and every `lower:` change between `stand` (20 A) and `legs`/`wheels` (40 A) require
  section 12's 5 s XT90-S key cycle so the new trip takes effect. Until both act-timing and retention are on record, treat a limb short on packs as unprotected below 50 A: power
  every new or reworked harness tethered first, where the supply limits a fault to 18.75 A, and keep the packs
  out while a trunk is open.
- The e-stop is an IDEC XW1E-BV402MFR, or the in-stock Schneider XB5AS8444: two NC contacts and no NO, push to
  stop, pull or turn to reset. On the bench at C1 only its second NC is wired, with cutoff 2, in the timer relay's
  trigger loop. The first NC and a second cutoff go to the bridge on jumpers at C3b, and both are soldered into
  the harness at C6.
- The dump resistor goes on the board's PRE/DIS_R terminals through a 3 A 58 V MINI fuse (Littelfuse 0997003.WXN)
  in an inline holder. The board's e-stop cuts only the branch outputs, not the dump, so the fuse is what ends a dump
  that will not stop: 48 V across 10 ohm is 4.8 A. A real dump lasts tens of milliseconds. The board will not power
  on with its pre-charge resistor open, so a blown fuse shows at the next key-in. C1 qualifies the value.
- The RC relay's COM and NO sit in series in the FRM01's 5 V trigger loop (its NC contact is not used): RUN
  (~2000 us, matching `rc_input.h`'s 1700 to 2200 us run band) energizes the relay and closes COM-NO to hold CH1 high;
  STOP (~1000 us), a lost signal, an unplugged channel 5 lead, a dead receiver or a dead coil all de-energize the relay
  and open COM-NO, dropping CH1 so motor power cuts 0.3 s later. In the transmitter, set the receiver's failsafe for
  channel 5 to the stop position (~1000 us), so losing the transmitter opens the relay's NO contact, dropping CH1 and
  cutting motor power in hardware. Channel 5's signal also goes to the IMU bridge (GPIO 5), and the robot counts as
  stopped unless that signal says run. So a transmitter that is off, unbound or out of range, or a receiver without
  power, also stops it, in software.
- The power board's 5 V output feeds the stop chain and nothing else: the RC receiver, through it the RC relay,
  and the stop delay relay, about 0.25 A of its 2 A. The USB hub has its own 12 V to 5 V converter, 3 A, on the
  mini PC's 12 V rail behind its own 3 A fuse. On the board's 5 V, a shorted VBUS in a wrist camera lead, which
  runs through five joints, would brown out the relay that holds motor power on and cut all four branches with no
  damping; now it folds the hub's converter and the stop chain does not notice. The 24 V to 12 V converter (the
  computer, the hub's converter and, through its own 3 A fuse, the phone's 20 W USB-C PD module) runs from the
  board's 24 V output: 3.0 A of that output's 4 A at the hub's estimated 1.4 A, 3.4 A with the hub's converter at
  its full 3 A. Leave the board's 12 V output empty: its regen dump works only while that output
  is on, its rating is 2 A, and two grippers closing at their 1.6 A limit would overload it, folding the output and
  turning the clamp off with no message (PWR-06).
- The servo bus has its own converter, a Mean Well RSDW60G-12 (18 to 75 V in, 12 V 5 A). Its input tees off the
  bus on the board side of the XT90-S key, on 14 AWG, through a 5 A 58 V MINI fuse (Littelfuse 0997005.WXN) in an
  inline holder at the tee. Its output goes only to the servo adapter's 12 V input. The Waveshare Bus Servo Adapter (A)
  has 2 parallel 3-pin Molex 5264 bus sockets and ships with no servo cables, so Order 2's `leads` line adds a passive
  3-pin Molex 5264 bus splitter (or 4-port bus hub) expanding it to three branches: left gripper (1.5 m extension),
  right gripper (1.5 m extension), and neck pan (300 mm 5264 F-F cable, covering the 225 mm run where an STS3215's
  included 150 mm lead falls short; neck tilt daisy-chains from neck pan's second port on one of the included 150 mm
  leads). The key switches it with everything else. The e-stop and the RC stop cut only the actuator branches, not it,
  so software freezes the servos on a stop, as C6 checks. Its under-voltage lockout is 16 V, so a pack the robot has
  stopped using still feeds it until the key is pulled.
- Label both ends of every cable with its joint code.
- Batteries charge outside the robot, in the LiPo bag, never unattended.

## 8. Commissioning

Each step names the command that does it and what must be true before moving on. Software setup is in
`docs/software.md`.

| Step | What | Command | Pass when |
|---|---|---|---|
| C1 | Power board on the bench supply, in three stages. (1) Before first power: the pre-cover and post-cover mains and tether continuity checks in section 5 (before X13 is bolted on and before the tether is bolted to +V/-V, where + to - reads open; once bolted and powered on, confirm +48.0 V with the right polarity at the XT90 before plugging into the fuse lead). Then the two ground readings section 7 rests on, by meter, recorded beside C1: the power board's BAT-, the negative pin of its 24 V output socket and the negative pin of its 5 V output socket, each under 1 ohm to the others (one that is not is a stop and a question: the stop chain and the PC are both referred to that one negative); and the CAN hub on nothing but the wiring kit's USB-C to USB-A cable, from a channel's GND pin to each of the two outer contacts in the cable's USB-A plug, pin 1 (+5 V) and pin 4 (ground), the probe tip on the contact and off the plug's metal shell. Which outer contact is which depends on the side the plug is seen from, so meter both: one under 1 ohm means its CAN side shares the USB ground (that contact is pin 4), both over 1 Mohm that it is isolated, and anything else is a stop and a question (Neon re-check 2026-12-02, tk1-hardware-6 R6-2). Not to the USB-C socket's shell, which a hub may tie to its ground through a resistor and capacitor or not at all, so a hub whose CAN side shares the USB ground could read as isolated (Neon re-check 2026-12-02, tk1-hardware-2 R2-1, R2-2; tk1-hardware-4 R4-1). (2) Board alone: the bench power path (wall, LRS-600-48 on 115 V, tether with its 20 A fuse at the supply end, the 50 A fuse lead, the XT90-S key, the board's battery input), the dump resistor on PRE/DIS_R through its 3 A fuse, clamped on thermal paste to the consumables line's 150 mm aluminium plate (390 g) on a non-flammable surface (its hot spot reaches 200 C), the CAN hub on can4 with its GND pin wired to the negative of the board's 5 V output (section 7) through a Micro-Fit 3.0 pigtail from the board-plugs line, seated with the key out once the arrival check has read the socket's pitch as 3.0 mm; before its negative goes to the hub, key in with the pigtail's far end free and meter it, 4.75 to 5.25 V with the lead you mark + positive, then key out (a reversed pinout would put 5 V on USB ground), and meter the 24 V pigtail the same way before anything is wired to it; a clamp meter on the tether. The leads are `docs/harness.md`'s bench hookup. No actuator and no stop wiring yet. The key is the main switch. (3) The bench stops: the e-stop's second NC and one ST-22 cutoff held to the resistor's body by a stainless steel cable tie over thermal paste (nylon softens far below the 200 C the resistor reaches and Kapton's adhesive creeps, and a cutoff that lifts off never trips) in the timer relay's trigger loop, and the RC relay wired COM-NO (fail-safe; stage 2 tests whether the board latches during the receiver's ~1 s link time). The e-stop's first NC stays unwired until C3b wires it to the IMU bridge on the bench; it joins the harness at C6 | `sysid.bench power-setup --channel can4 --source bench`, `sysid.bench power-raw --channel can4 --seconds 120 --out logs/power/c1_raw.csv`, `sysid.bench power-vmbus --channel can4 --motor-power off`, `sysid.bench power-vmbus --channel can4 --motor-power on --no-bridge`, `sysid.bench power-status --channel can4`, `sysid.bench power-clear --channel can4 --no-bridge`, `sysid.bench power-clamp-test --channel can4`, `sysid.bench power-overcurrent-test --channel can4`, `sysid.bench power-read-clamp --channel can4`, `sysid.bench power-key-cycled --channel can4 --wait-cycle` | Stage 2, the boot latch: a jumper on the board's e-stop terminal. In DIP MODE 00 (switches `SEQ0` and `SEQ1` both off), two runs a hand can do: key in with the jumper on and pull it after 5 s; then key in with the jumper off and close it after 5 s. Record motor voltage and bit 22 each time. Pull the key (power off: RobStride V1.3 forbids switching modes while powered), flip `SEQ0` and `SEQ1` to MODE 11, and repeat both runs, read with this in mind: in MODE 11 the board powers nothing at key-in, its 24 V output included, until a remote or a CAN command switches it on (manual, page 6), and the robot's PC runs from that 24 V output. So MODE 11 can be chosen only with the PC's converter moved ahead of the board (the last row of `docs/plan.md`'s "What only hardware can prove"). Pull the key again and return `SEQ0` and `SEQ1` to 00 before continuing. Where motor power stays off, try `power-clear`, then `sysid.bench power-restart --channel can4 --no-bridge` (the control frame's restart byte; during `power-restart`, meter the board's 24 V output and record whether it drops: on the robot the PC runs from it, and time the CAN silence in `power-raw` and note whether auto-report resumes on its own so the daemon's restart detection and `status.power_board.restarts` cover unattended restarts), then a key cycle, and record which restores it. The answer decides how the COM-NO trigger loop boots: the RC relay stays wired COM-NO so RUN (~2000 us, matching `rc_input.h`) holds CH1 high and STOP, signal loss, an unplugged lead, or a dead receiver/coil opens COM-NO (fail-safe; never wire COM-NC, which inverts RUN/STOP and silently defeats the hardware stop on signal or power loss). If a closed input before the receiver links leaves the board unlatched (or `power-clear` restores it), COM-NO works straight off the board's 5 V; if the board latches a closed input at boot unrecoverably, the fix is a two-stage power-up from a 48-to-5 V converter ahead of the key (keeping COM-NO), the owner's call together with the PC-converter question in `docs/plan.md`. Stage 2, initial setup and status bit: run `sysid.bench power-setup --channel can4 --source bench` first (plus a 5 s key cycle if needed so it takes effect): this enables automatic status reporting (`auto_report`) and writes `0x6004 = 1` (RF remote off) so `power-raw` receives periodic status frames and the clamp test's key-cycle read-back below actually tests whether `0x6004` survived. Then, with `power-raw` running, switch motor power off with `power-vmbus --channel can4 --motor-power off` and back on with `power-vmbus --channel can4 --motor-power on --no-bridge`, then close the e-stop terminal with the jumper, and record which raw status bit follows each. If bit 22 does not follow the jumper, the daemon's stop cross-check needs another signal before C6. Stage 2, actuator faults: nothing in order 1 can raise one on purpose. The actuator's overvoltage limit is 60 V, the supply trims only from 45.6 to 52.8 V, and its own trip starts at 55.2 V. So the type 21 fault frame and the byte order of its fault value (`lowlevel` reads it low byte first) stay unproven until a real fault shows one: keep `candump can0` logging through C3 and C4, and record the first one seen. Stage 2, writes: the board's newer manual (V1.5) says parameter writes act only after a power cycle. Until C1 proves otherwise, pull the key for 5 s after every `power-setup` and put it back before any bench test. Trimming the supply: only through the 7 mm hole in the mains cover X13, cover on, with the insulated trimmer screwdriver, a meter on the output; the supply's LED shows through the 4 mm hole. Never a steel screwdriver, never the cover off. The trimmer works only with 100 to 120 V at the inlet (datasheet, note 3). If the supply shuts down on any of its protections, the LED goes dark and it stays off until it has been off at the wall for about 4 minutes (note 9): switched back on sooner, it looks dead. The discriminating clamp test: `sysid.bench power-clamp-test --channel can4` writes 45.0 V and reads it back (it refuses with a pack fitted). One fuse plan covers the clamp test and the fuse test, which pull opposite ways on the same dump. Before `power-clamp-test`, pull the key, swap the 3 A dump fuse for the spare 20 A MINI, so the test cannot open it, and key back in; every fuse swap here is made with the key out. Then run `power-clamp-test`, and do not pull the key again until the first 52 V check is done: a key-out between the write and that check is a power cycle, which would read a board that acts only after one as acting at once, and a board that loses the write at power-off as never acting (Neon re-check 2026-12-02, tk1-hardware-6 R6-1). Trim the supply to 52 V: a 5.2 A jump on the clamp meter means the clamp is live. End a dump by trimming down to 45.6 V, or abort it by the key after 10 s. Jump or none, trim back to 48.0 V on the meter before the key comes out: a board that acts only after a power cycle shows no jump here, and keyed in at 52 V with the 20 A fuse in it dumps at once (Neon re-check 2026-12-02, tk1-hardware-7 R7-1). Then pull the key for 5 s, put it back and run `power-read-clamp`, which only reads: it prints the clamp setting the board kept and its RF remote setting, 0x6004, which `power-setup` also writes. Do not run `power-clamp-test` again here: it writes before it reads, so its read-back cannot show what the board kept. Then trim to 52 V once more as the proof: a jump now means the board kept 45.0 V through the power cycle. End a dump as before: trim down to 45.6 V, pull the key, trim back to 48.0 V and key in. With no jump, trim straight back to 48.0 V. Either way the supply reads 48.0 V before `power-overcurrent-test`, and `power-setup --source bench` refuses an input over 49 V after writing the pack setting (Neon re-check 2026-12-02, tk1-hardware-5 R5-4, tk1-hardware-7 R7-1). Record which of four outcomes it was, and whether 0x6004 and 0x8003 each survived the key cycle. The branch overcurrent trip, 0x8001, is tested for register write and key-cycle retention with the board alone: `power-overcurrent-test` writes 10 A, the lowest the board takes, and reads it back; pull the key for 5 s and run `power-read-clamp`, which prints the trip too. 10 A there means the board keeps the write, 80 A that it fell back to its default (this read-back checks retention only, not when 0x8001 acts; act-timing comes from the 52 V clamp test above unless proven directly on a branch load). Record which, then `power-setup --source bench` writes 20 A again. Its verdict depends on both the clamp outcome and the 0x8001 retention read-back: (a) The write acts at once and is kept: set `CLAMP_NEEDS_KEY_CYCLE = False` (silencing `clamp_cycle_owed`). If 0x8001 read back 10 A (persistent), keep `TRIP_NEEDS_KEY_CYCLE = True` (`trip_cycle_owed` stays active, and a single key cycle after factory 80 A or a `lower:` swap clears it) and narrow section 12's key rule to 0x8001 trip changes (do not delete section 12's key rule while `TRIP_NEEDS_KEY_CYCLE` is `True`; once RobStride or the >10 A branch-load test below proves 0x8001 also acts at once, set `TRIP_NEEDS_KEY_CYCLE = False` and delete section 12's key rule). If 0x8001 read back 80 A (volatile, lost at power-off), do not call it fine and do not keep `TRIP_NEEDS_KEY_CYCLE = True` (pulling the key would wipe 0x8001 back to 80 A on every boot in an infinite loop, and an unproven volatile 0x8001 could be cycle-only and never act): prove 0x8001's immediate act-timing via RobStride or the >10 A branch-load test below before any pack session — if proven to act at once, set both `CLAMP_NEEDS_KEY_CYCLE = False` and `TRIP_NEEDS_KEY_CYCLE = False` and delete section 12's key rule; otherwise stop and ask before any pack session. (b) At once, and lost at power-off (0x8003 then reads its 58 V default): set `CLAMP_NEEDS_KEY_CYCLE = False` (the clamp warning would tell the operator to pull the key, the one action that resets 0x8003). If 0x8001 read back 10 A (persistent), keep `TRIP_NEEDS_KEY_CYCLE = True` (a single key cycle after factory 80 A or a `lower:` swap persists 0x8001 so `trip_cycle_owed` clears on the next boot, while the daemon rewrites the immediate 0x8003 at start) and narrow section 12's key rule to 0x8001 trip changes (do not delete section 12's key rule while `TRIP_NEEDS_KEY_CYCLE` is `True`; once 0x8001 immediate act-timing is proven on its own, set `TRIP_NEEDS_KEY_CYCLE = False` and delete section 12's key rule). If 0x8001 read back 80 A (volatile, lost at power-off), do not call it fine and never leave `TRIP_NEEDS_KEY_CYCLE = True` (pulling the key would wipe both 0x8003 and 0x8001 back to defaults in an un-clearable boot loop, and an unproven volatile 0x8001 could never activate): prove 0x8001's immediate act-timing via RobStride or the >10 A branch-load test below before any pack session — if proven to act at once, set both `CLAMP_NEEDS_KEY_CYCLE = False` and `TRIP_NEEDS_KEY_CYCLE = False` (the daemon writes both at every start and restart) and delete section 12's key rule; otherwise stop and ask before any pack session. (c) Only after a power cycle, and kept: keep `CLAMP_NEEDS_KEY_CYCLE = True` and section 12's key rule; here only a 10 A read-back on 0x8001 is fine without further proof (keep `TRIP_NEEDS_KEY_CYCLE = True` too, and section 12's key rule covers both 0x8003 and 0x8001). If 0x8001 reads 80 A after the key cycle, the daemon's start-up write never takes effect if 0x8001 needs a cycle (every power cycle resets it to 80 A and keeping `TRIP_NEEDS_KEY_CYCLE = True` would loop forever), so stop and ask before any pack session unless RobStride or the >10 A branch-load test below proves 0x8001 acts at once on its own (in which case set `TRIP_NEEDS_KEY_CYCLE = False` while keeping `CLAMP_NEEDS_KEY_CYCLE = True` and section 12's key rule for 0x8003). (d) Only after a cycle, and lost by it: the board can hold neither a bench clamp nor a cycle-only 0x8001 trip, so the tether would rest on the supply's own trip and a limb short on packs would run against 80 A. Stop and ask before any tethered or pack session. Direct proof of 0x8001 act-timing (mandatory before any pack session if 0x8001 read back 80 A without RobStride's written confirmation; optional if 0x8001 persisted at 10 A) within the bench supply's 12.5 A rating, using order 1's `branch-load` kit (two Arcol HS100 8.2 ohm 100 W resistors in parallel on the 390 g aluminium plate with thermal paste: ~4.1 ohm, ~11.7 A / 562 W at 48.0 V, 1,000 W 5 s combined pulse rating; even at +/-5% tolerance it stays between 11.1 and 12.3 A, strictly above 10 A and under the supply's 12.5 A limit) wired through an open DC-rated switch (>= 60 V DC, >= 15 A) on an XT30 lead: Step 1: establish a verified >= 20 A active baseline first (the retention test above key-cycled 10 A into hardware on a persistent cycle-only board; apply `CLAMP_NEEDS_KEY_CYCLE = False` first if clamp outcome (a) or (b) already proved 0x8003 acts at once): confirm the supply reads 48.0 V on the meter; on a persistent 0x8001 board (read back 10 A), run `sysid.bench power-setup --channel can4 --source bench` (writes 20 A), start `sysid.bench power-key-cycled --channel can4 --wait-cycle`, then pull the key for 5 s, key back in, and let soft-start complete while it watches CAN (the bench mini PC runs from its own wall adapter, so its Linux boot ID does not change across a key pull; during `--wait-cycle`, pull only the XT90-S key — never the CAN lead or USB-CAN hub — since a >= 5 s CAN unplug looks identical to silence without a board-side restart signature, and record from C1 whether any volatile register such as `auto_report` or `0x6004` resets on power cycle), and run `power-read-clamp` to confirm the trip reads 20 A (never 10 A); on a volatile 0x8001 board (read back 80 A, where `TRIP_NEEDS_KEY_CYCLE` stays `True` until step 4 proves immediate act-timing), do not run `power-key-cycled` yet (it rejects 80 A != 20 A by design — if you ran `power-setup --source bench` after the retention check, pull the key for 5 s and key back in, which leaves 0x8001 at 80 A and activates 0x8003 = 48.0 V in outcome (c)), then run `power-read-clamp` to confirm the trip reads 80 A (never 10 A; steps 2 to 4 use a purely resistive load with no regen). Step 2: run `power-vmbus --channel can4 --motor-power off`, fit the branch-load XT30 female lead onto one branch output with its open DC-rated switch in series (never hot-plugging bare pins or the board's XT30 under 48 V, and never leaving the load closed across key-in or `--motor-power on`, where 10 ohm `PRE/DIS_R` plus 4.1 ohm forms a divider holding the bus near 13.7 to 14.0 V and trips bit 14 `"soft start fault"` instead of testing 0x8001), then run `power-vmbus --channel can4 --motor-power on --no-bridge` and confirm with `power-status --channel can4` that motor power is on with no fault. Step 3: negative control at the >= 20 A baseline: close the DC switch for 1 s and open it again while watching the tether's clamp meter (~11.7 A settles on the 2-3 Sa/s UT210E during a full non-tripping 1 s pulse) and the LRS-600-48 green LED through X13's 4 mm hole; confirm the branch stays on, the supply LED stays lit (proving supply OCP did not trip), and `power-status --channel can4` shows no fault (if the supply LED goes dark, switch the supply off at the wall for about 4 minutes per note 9; you may trim the supply down slightly, e.g. to 46.0 V where 46.0 / (4.1 x 1.05) = 10.7 A still clears the 10 A trip while dropping nominal load from 11.7 A to 11.2 A, and retry once — never remove one 8.2 ohm resistor, which drops current to 5.85 A below 10 A — and if the supply still trips, stop and ask before any pack session). Step 4: before-key-cycle check: run `sysid.bench power-overcurrent-test --channel can4` (writes 10 A) and do not pull the key yet; with the branch already energized and soft-start complete, close the DC switch for at most 1 s (release after 1 s if the branch has not opened) while watching the clamp meter and the LRS-600-48 green LED, then run `power-status --channel can4`. Either bit 3 (`"sampled overcurrent"`) or bit 12 (`"branch overcurrent"`) with `motor_power_on=False` and the LRS-600-48 green LED still lit counts as a valid trip before the key cycle (record which bit fired); the V1.3 manual specifies a ~30 ms software overcurrent delay, which beats the UT210E clamp meter's 2-3 Sa/s (333-500 ms, no MIN/MAX or inrush capture) display refresh, so a clean bit 3 or bit 12 trip with the supply LED still lit may read 0.0 A or only a brief low blip on the clamp meter and is still valid. The ~11.7 A (or ~11.2 A at 46.0 V) clamp-meter reading is required only on a non-tripping 1 s pulse to confirm the load switch and resistors actually drew >10 A rather than being open-circuit. Bit 14 (`"soft start fault"`), undervoltage faults (bits 5/7), any other fault, a non-tripping 1 s pulse failing to draw >10 A on the clamp meter (open circuit), or a dark supply LED (supply OCP) is inconclusive. If it tripped cleanly, clear it with `power-clear --channel can4 --no-bridge` or a key cycle. Step 5: after-key-cycle check (persistent boards only; on volatile boards that read back 80 A, pulling the key resets 0x8001 to 80 A so only step 4's before-cycle check applies, giving either trips at once or inconclusive): if a persistent board did not open in step 4 (and the clamp meter confirmed >10 A draw during that non-tripping 1 s pulse), confirm the DC switch is open, pull the key for 5 s, key back in (let `PRE/DIS_R` soft-start finish with the switch open), confirm with `power-status` that motor power is on with no fault and with `power-read-clamp` that 0x8001 still reads 10 A, then repeat step 4's switched <= 1 s load pulse, supply LED check, and `power-status` bit 3 (`"sampled overcurrent"`) or bit 12 (`"branch overcurrent"`, not bit 14 `"soft start fault"` or undervoltage bits 5/7) check (again, a ~30 ms cut beats the UT210E's 2-3 Sa/s refresh, so clamp current is required only on a non-tripping 1 s pulse). Read the verdict: trips before the key cycle means 0x8001 acts at once; on persistent boards, trips only after the key cycle means 0x8001 acts only after a power cycle; no bit 3 or bit 12 trip (including a volatile board that does not open before the key cycle), bit 14 `"soft start fault"`, undervoltage bits 5/7, or a dark supply LED is inconclusive, so stop and ask before any pack session. With motor power off (`power-vmbus --channel can4 --motor-power off` or key out), unplug the branch-load lead, trim the supply back to 48.0 V on the meter if moved, and update `CLAMP_NEEDS_KEY_CYCLE` and `TRIP_NEEDS_KEY_CYCLE` in `lowlevel/powerboard.py` per the proven C1 verdict first (setting `CLAMP_NEEDS_KEY_CYCLE = False` for outcomes (a)/(b) and `TRIP_NEEDS_KEY_CYCLE = False` only if step 4 proved 0x8001 acts at once). Then finish with `power-setup --source bench` (writes 48.0 V and 20 A; left at 52 V it refuses and writes the pack setting): if either `CLAMP_NEEDS_KEY_CYCLE` or `TRIP_NEEDS_KEY_CYCLE` remains `True` (outcome (c) or persistent cycle-only 0x8001), start `sysid.bench power-key-cycled --channel can4 --wait-cycle`, then pull the key for 5 s and key back in while it watches CAN so 10 A is never left active (and if the other register is volatile — outcome (b) with `TRIP_NEEDS_KEY_CYCLE = True`, or outcome (c) with volatile immediate 0x8001 — run `power-setup --source bench` once more without pulling the key so 48.0 V and 20 A stay live in RAM); if both flags are now `False` (outcomes (a)/(b) with proven-immediate 0x8001, including volatile 0x8001), do not pull the key after `power-setup --source bench` (a key pull wipes volatile settings back to 80 A / 58 V) and run `sysid.bench power-key-cycled --channel can4` (no `--wait-cycle` needed once both flags are `False`) to clear any leftover `/var/lib/tk1/key-cycle-owed` record from C1 while leaving 48.0 V and 20 A live entering the fuse test and C3/C4 (if step 4 was inconclusive on a volatile 0x8001 board, leave `TRIP_NEEDS_KEY_CYCLE = True` and stop before any pack session). If the read-back says no reply, record the raw reply from `power-raw` and correct `powerboard.parse_param`. If `power-clamp-test` (`0x8003`) or `power-overcurrent-test` (`0x8001`) answers with the old value and prints `NOT TAKEN`, the board ignored the write (or queues writes until reboot): do not treat a `NOT TAKEN` write as testing `45.0 V` or `10 A`; check `power-read-clamp` after a 5 s key cycle to see whether the test value appeared only on reboot (and for `0x8003` re-check at 52 V; if neither took, treat `0x8003` as outcome (d)), then run `sysid.bench power-setup --channel can4 --source bench` (which reconciles `/var/lib/tk1/key-cycle-owed` back to `48.0 V` and `20 A` so the ignored test write never wedges the record), start `sysid.bench power-key-cycled --channel can4 --wait-cycle`, pull the key for 5 s, and key back in while it watches CAN, and stop and ask before any tethered or pack session if the board still ignores `0x8003` or `0x8001` writes. Dump fuse: pull the key, swap the 20 A MINI back for a new 3 A fuse, and 20 key-ins do not open it (C1 tests 0 actuators on the bare board only; C7 with 10 arm actuators and C9 with 22 actuators re-verify 10 cold key-ins against the full actuator bus capacitance, especially if C1 steps down to 2 A). Then the fuse test, the resistor on its plate (at least 300 g of aluminium) with the thermocouple on the plate: at 48.0 V, `power-clamp-test` again (in outcome (c), pull the key for 5 s and put it back, or the write has not yet acted), trim to 52 V, and hold the dump with no abort until the fuse opens or 60 s pass (5.2 A is 173% of 3 A; the fuse's table allows a good one up to about 40 s, and 60 s of 270 W is already 16 kJ into a 100 W resistor). Pass: it opens within 60 s; note the time. If it has not, pull the key, trim the supply back to 48.0 V on the meter, let the plate cool under 35 C on the thermocouple, and step down within the 58 V MINI family: order 1 buys five 2 A fuses for that. Fit a 2 A, key in, run `power-setup --source bench` and (in outcome (c)) start `sysid.bench power-key-cycled --channel can4 --wait-cycle` while pulling the key for 5 s and keying back in, and repeat the 20 key-ins and both fuse tests with it: keyed in at 52 V on a board that kept 45.0 V, the new fuse would carry a dump at once (Neon re-check 2026-12-02, tk1-hardware-6 R6-1). Then the low end, which is where a stuck dump on packs sits: at 43 to 45 V it draws 143 to 150% of 3 A, and the 0997 table lets a good fuse carry 135% for up to 600 s, 200 W into a 100 W resistor. With the key out, trim the supply back to 48.0 V on the meter (keyed in at 52 V on a board that kept 45.0 V, a dump starts at once, and `power-clamp-test` refuses any input over 49 V), and let the plate cool under 35 C on the thermocouple: the 52 V test put up to 16 kJ into it. Then fit a new fuse of the rating under test (3 A, or 2 A after a step-down), key in, run `power-clamp-test` (and outcome (c)'s key cycle), trim to 52 V to start the dump, and trim down to 47.5 V within 10 s while it runs (the board holds a dump until the bus is under its clamp plus 2 V, 47 V; if it stops, pull the key: that fuse is aged, so trim back to 48.0 V, fit a new one, let the plate cool and start again from the key-in, `power-clamp-test` and outcome (c)'s key cycle, since a key-out resets a clamp outcome (b) does not keep): 4.75 A, 158% of 3 A (238% of 2 A), the nearest the board comes. Pull the key at once if the plate reaches 100 C: that is a fail, not a reading to wait out. Pass: it opens within 2 minutes of the start, the seconds at 52 V counted in it, and the plate stays under 100 C; note the time (Neon re-check 2026-12-02, tk1-hardware-1 F1, F4). If not, pull the key, trim back to 48.0 V, let the plate cool under 35 C, step down within the 58 V MINI family, key in, run `power-setup --source bench` and (in outcome (c)) start `sysid.bench power-key-cycled --channel can4 --wait-cycle` while pulling the key for 5 s and keying back in, and repeat the 20 key-ins and both fuse tests (Neon review 2026-12-02, M15). With the fuse open and before any key cycle, run `power-vmbus --channel can4 --motor-power off`, then `power-vmbus --channel can4 --motor-power on --no-bridge`, and record the status bits: that is what a fuse opening mid-session looks like. Then pull the key (the bus over 47 V keeps the dump switched on, and a fuse fitted live would carry it at once), trim back to 48.0 V, fit a new fuse of the passing rating (3 A, or 2 A if you stepped down — note order 1 buys five 2 A fuses, leaving two spares after a step-down: two opened in the 52 V and 47.5 V tests and one fitted), key in, run `power-setup --source bench`; whenever `CLAMP_NEEDS_KEY_CYCLE` or `TRIP_NEEDS_KEY_CYCLE` is `True` (outcome (c), or any persistent 0x8001 board that skipped the optional direct proof and still has an active record in `/var/lib/tk1/key-cycle-owed`), start `sysid.bench power-key-cycled --channel can4 --wait-cycle`, pull the key for 5 s, and key back in while it watches CAN so `/var/lib/tk1/key-cycle-owed` is cleanly cleared on the wall-powered bench PC, and if that key cycle reset a volatile register (outcome (b)'s volatile 0x8003 or outcome (c)'s volatile 0x8001), run `power-setup --source bench` once more without pulling the key so 48.0 V and 20 A stay live entering C3/C4 (Neon re-check 2026-12-02, tk1-hardware-5 R5-4). A fuse that has carried a forced dump is aged: fit a new one after every forced dump, which is why ten are bought. Stage 3 opens with the timer relay alone on the bench, powered from the power board's metered 5 V output pigtail (verified 4.75 to 5.25 V in stage 2, or a 5 V bench supply if owned), before its COM/NC output is wired to the board's e-stop terminal. Solder a 3.3 kohm resistor from CH1 to DC-; it stays there on the robot, so an open loop reads low instead of floating between the module's 1.5 V and 3 V thresholds. Set function 10, T1 = 0.3 s. With CH1 held at 5 V for 60 s the relay stays on (a one-shot would drop it after 0.3 s: wrong mode, or the wrong module). Open CH1, as a pressed e-stop does, rather than grounding it: it releases. Hold CH1 high again and pull the module's 5 V: it releases at once. Then the start the robot makes: apply 5 V to the module with CH1 open (pulled low by the 3.3 kohm resistor), confirm the relay stays de-energized (NC closed), wait about 1 s, then apply 5 V to CH1: the relay must pull in and open NC (on the robot COM-NO closes only after the receiver links, about 1 s after the board's 5 V comes up). If stage 2 chose the two-stage power-up ahead of the key, also test a pre-energized boot: tie CH1 to the 5 V lead first and only then apply 5 V to the module, confirming the relay pulls in. A module that fails any of these checks is not used. A module whose T1 can be keyed only in whole seconds is not used: at 1 s a daemon that has run away keeps motor power for a second after a press, where 0.3 s is all the damping needs; buy one that keys 0.1 s steps (Neon review 2026-12-02, M15). Next, check the RC PWM relay's boot protection before wiring the loop: power the receiver and RC relay with the transmitter already at RUN (~2000 us) and record whether COM-NO closes on its own or refuses to energize until channel 5 is toggled STOP then RUN; note the required power-up switch order in the build log. Then time the receiver and RC relay with a stopwatch over five key-ins using that recorded power-up switch order: if COM-NO closes on its own, time key-in to the RC relay's click (the receiver's link time); if boot protection holds COM-NO open until channel 5 is toggled STOP then RUN, record both the receiver's link/failsafe-clear time and the key-in-to-COM-NO-close time in that switch order, and verify stage 2's 5 s boot-latch result covers it. Before wiring NC 2 into the live 5 V loop (key out, leads disconnected), verify by meter that both e-stop NC contacts (NC 1 and NC 2) read closed released and open on a press. Then wire the loop and measure the delay on a load that shows the cut: an LED in series with the 4.7 kohm 1 W resistor across a branch output (10 mA at 48 V). Film the e-stop button and the LED at 240 fps for ten presses and count frames from each press to the LED going dark; a meter's display refreshes two to four times a second and cannot time this (note: the V1.3 board has electrolytic capacitors beside each branch XT30 socket; if load-side capacitance makes the LED fade slowly over more than 0.1 s after the relay clicks instead of snapping dark through 4.7 kohm, time to the first frame the LED visibly dims, or parallel the bridge-bench line's 1 kohm 10 W ceramic or wirewound bleeder resistor across the branch output — 2.3 W at 48.0 V, >4x derated, and 2.8 W at 52.8 V max bench trim, >3.5x derated, cutting the RC decay nearly 6x — or repeat once with C3's uncommanded actuator connected; never put a 1/4 W bench resistor such as the 120 ohm CAN terminator across the 48 V branch, where 120 ohm dissipates 19.2 W and burns immediately). Pass: all ten inside 0.25 to 0.45 s (60 to 108 frames); record the shortest and the longest. If the shortest sits on the lower bound, set T1 to 0.4 s and repeat. Film switching the transmitter off the same way and record its time to the cut. Then confirm live that the e-stop, the transmitter's stop switch, switching the transmitter off, and the heat gun on the cutoff each cut the branch outputs. Record how the board recovers from a stop in section 8's recovery table |
| C2 | Power board telemetry | `sysid.bench power-status --channel can4` | Battery volts within 0.5 V of a multimeter. Because `power-status` decodes through `lowlevel.powerboard.parse_status` using `VOLTS_ORDER`, the meter check already fails at 48.0 V when the order is wrong, while byte-symmetric codes (such as 43.69, 46.26, and 48.83 V) pass under either order and narrow byte-swap alias bands (22 narrow bands every 2.56 V across 15.36 to 69.39 V, such as 43.52-43.79, 46.08-46.35, 48.64-48.91, and 51.20-51.47 V, whose swapped bytes land in 0 to 70 V) can alias a flat or full pack under the wrong order; therefore the order is settled directly from the raw log and written down: with the meter on the board's input reading 48.0 V, open `logs/power/c1_raw.csv` (C1's `power-raw` log) and record the first two data bytes of a status frame. `c0 12` is low byte first (0x12c0 is 4800, in hundredths of a volt); `12 c0` is high byte first. Record which. The driver reads one order, the constant `lowlevel.powerboard.VOLTS_ORDER`, which ships as low byte first (`VOLTS_ORDER_VERIFIED = False`): if the log shows `12 c0`, change `VOLTS_ORDER` to `">H"`, then set `VOLTS_ORDER_VERIFIED = True` in `lowlevel/powerboard.py` and rerun `pytest tests/test_powerboard.py` before C7 fits the packs. While `VOLTS_ORDER_VERIFIED` is `False`, each daemon session proves byte order from the first non-alias in-range frame and keeps `voltage_untrusted` true across alias bands (refusing stand and `power-clear` when a swapped reading is below 43.2 V, tripping below 40.8 V, holding any latched battery cut, and refusing the 48.0 V bench clamp when a swapped reading exceeds 49.0 V such as 46.28 V <-> 51.38 V); `power-clear` beside a running daemon shares that session proof, whereas standalone `power-vmbus on`, `power-restart`, and `power-clear` without a daemon check a single status snapshot and refuse any `< 43.2 V` swap alias until `VOLTS_ORDER_VERIFIED = True` is set at C2 so every session starts proven and a resting pack in an alias band is never refused. It no longer guesses: a parser that tried both orders read 38.56 to 38.67 V from a high-first board as 41 to 69 V, which clears the low-battery latch, and with the constant wrong 48.0 V reads 491.7 V, which nobody can miss (`power-setup` then refuses the bench setting and names the constant). Current field layout (from `logs/power/c1_raw.csv` right at C2, before C4): inspect the 29-bit hex `can_id` column of a Type 03 status frame (`0x03______`) in `logs/power/c1_raw.csv`, because the V1.3 manual's Size header (p. 10, matching Types 05 and 07) puts `POWER_ID` (`0xAA`) in bits 16 to 23 and 16-bit current in bits 0 to 15 while its prose says bits 16 to 23: (1) `0x03AA____` means `POWER_ID` is in bits 16 to 23 and current is `can_id & 0xFFFF` (bits 0 to 15; `(can_id >> 8) & 0xFFFF` as currently coded would read ~435 A at 0 A load); (2) `0x03____AA` means `POWER_ID` is in bits 0 to 7 and current is `(can_id >> 8) & 0xFFFF` (bits 8 to 23, as currently coded); (3) `0x03__FEAA` or an 8-bit field in bits 16 to 23 means current is `(can_id >> 16) & 0xFF` (moving in 2.56 A steps under the 16-bit shift). Record the raw `can_id` hex and update the current bit-slice in `lowlevel/powerboard.py` if needed before C4. Then, during C4's hold, with one actuator holding its weights, the status current agrees with the clamp meter on one conductor of that actuator's branch lead, not on the tether, which also carries the board's own draw: within 10% or 0.1 A, whichever is larger. The can4 unplug check needs the daemon, so it is in C7 |
| C3 | Each actuator, alone on the bench: ID, firmware, position range, and the angle after a power cycle away from zero. In order 1 the RS02, RS00 and EL05, one of each arm model, and the legs' spare RS03 that C4 loads; then every actuator as its order arrives | `sysid.bench scan --channel can0`, `sysid.bench set-id --channel can0 --from 127 --to <ID>`, `sysid.bench version --channel can0 --id <ID>`, `sysid.bench zero --channel can0 --id <ID>`, power-cycle | It answers on its joint's ID (`docs/img/wiring.svg` lists them). All units of a model run the same firmware: `sysid.bench version --channel can0 --id <ID>` prints the version each actuator reports; record it. RobStride's `OTA/OTA.py` only flashes: update with it only by its protocol PDF. `zero` writes the CAN watchdog (0x7028) back to its factory 0 before it saves, so no unit keeps a bench profile's 0.1 s watchdog through a power cycle; the daemon writes its own 100 ms at every start (review 2026-12-01, TKC-7). Setpoint through STOP, once per model, housing clamped and nothing on the output, straight after `zero` (`<id>` is the ID in two hex digits): `cansend can0 0300FD<id>#0000000000000000` (ENABLE), `cansend can0 018000<id>#80008000028F0A3D` (hold at 0, kp 5 N·m/rad, kd 0.2; RS03 and RS06: `#8000800000420083`), `cansend can0 0400FD<id>#0000000000000000` (STOP). Turn the output about 1 rad by hand and send the ENABLE line alone. If it springs back toward zero, the firmware keeps its setpoint through STOP; if it stays, it clears it. Send the STOP line and record which in the build log. If it sprang back, check frames sent in reset: with it stopped, send `cansend can0 018000<id>#8000800000000000` (no torque, every model), turn the output about 1 rad by hand and send the ENABLE line alone. If it springs back, the firmware ignores frames sent in reset; if it stays, it keeps them. Send the STOP line and record which. Either way the daemon, at start and when it re-enables after a branch cut, and the bench profiles send a no-torque setpoint on each side of ENABLE, so a drive of either kind runs a stale setpoint for one frame, about 0.15 ms, at most (TKC-3; check 2026-12-02, CRC-3). With the power off, meter from the housing to the negative power pin of its connector and record open or the ohms: section 7's grounding rests on it. After the power-cycle it reports a position between -pi and pi. Output threads and pins, before anything is bolted to a new model's first unit (review 2026-12-01, TKM-1, TKM-3): with the depth gauge, measure one output thread's full depth from the output face and record it. `output_screw()` already defaults to the vendor STEP's shallower `least_depth` (6.0 mm on the RS02, so A02 already ships with M4x12, and 4.7 mm on the RS06), where the drawings list 7.0 mm and 6.0 mm (`tests/test_actuator_interfaces.py` holds the two open). Only two joints still rely on C3 confirming the deeper drawing thread depth before the next order cuts parts for that model: on the RS02 (order 1), A01's six flat heads into the shoulder pitch output (7.0 mm drawing depth) have no stock length at 6.0 mm, so A01's seats must change before order 2; on the RS06 (order 2), L06's ankle screws (6.0 mm drawing depth) have none at 4.7 mm before order 4, so L06's boss goes to 7.9 mm or the screws sit on a washer. Then correct `spec/actuators.py`, rerun section 1's commands and use the screws they print. Then try an m6 pin in each output pin hole (4 m6 on RS03/RS02/RS06, 3 m6 on RS00) and gauge all three output pin holes with pin gauges in `0.01 mm` steps (`4.00–4.05 mm` on order-1 RS02/RS03 and order-2 RS06; `3.00–3.05 mm` on order-1 RS00), recording the largest pin that enters freely before placing orders 3 and 4: a pin that will not enter is an undersized or interference-band hole (under 4.012 mm on RS03/RS02/RS06 — 24% of RS06's `+0.05/0` band and 12% of RS03/RS02's `+0.10/0` band — or under 3 mm / 3.008 mm on RS00), recorded and never forced. On RS02/RS03/RS06, keep the three-pin `4 m6` wet-set design if holes gauge `>= 4.05 mm` (`>= 0.038 mm >= 0.030 mm` clearance over max `4 m6` `4.012 mm`); if holes gauge `4.03–4.04 mm` (within RS06's 84% `< 0.03 mm` band or RS03/RS02's 42% band), switch that joint before order 4 to undersized ISO 2338 `4 h8` (`3.982..4.000 mm`) slip pins (or ground `4 g6` precision pins outside ISO 2338) in Loctite 603 for `>= 0.03 mm` wet clearance with zero interference down to `4.000 mm`; if holes gauge `4.00–4.02 mm`, switch that joint via `cad/c3.py`'s `CONFIG = C3Locate(...)` flags (`locate_hip_yaw`, `locate_hip_roll`, `locate_hip_pitch`, `locate_knee`, `locate_ankle_pitch`) to 2-pin round+slot using hardened ISO 8734 `4 m6` pins (if `locate_hip_pitch != locate_knee`, `cad/leg.py` emits the knee RS03 adapter as `L16` with `L16.pdf` for Order 4's JLCCNC `±0.02 mm` upload; rerun every command in section 1 — `cad.export --files`, `cad.check`, `tools.bom`, `tools.fixtures`, `tools.harness`, `tools.arm_poses`, `tools.renders`, and `TK1_REQUIRE_CAD=1 uv run pytest`; section 4). On the order-1 RS00 (whose vendor drawing gives 3 mm with no tolerance), keep the three-pin wet-set design for `L13`+`L14` and `W06`+`W03`/`W04`/`W07` if diametral clearance over max `3 m6` (`3.008 mm`) is at least `0.03 mm` (hole `>= 3.04 mm`, recording `hole_tol` in `spec/actuators.py`); if under `0.03 mm`, set `locate_rs00=True` in `cad/c3.py` (`CONFIG = C3Locate(...)`, which updates both `L13`+`L14` and `W06`+`W03`/`W04`/`W07` together, then rerun every command in section 1 — `cad.export --files`, `cad.check`, `tools.bom`, `tools.fixtures`, `tools.harness`, `tools.arm_poses`, `tools.renders`, and `TK1_REQUIRE_CAD=1 uv run pytest`; two-pin round + `3.030 ±0.020 mm` CNC slot + `3.20 mm` free hole, banking the `3.0 mm` transfer punch firmly against the far end of the CNC slot away from hole #1 before striking to spot hole #2 on `L14` / `W03`/`W04`/`W07`, then drilling/reaming/filing `0.3 mm` toward hole #1 off the CNC adapter to match the centred `[-0.15, +0.15] mm` slot; section 4). Angle check, on each of the three order-1 arm models: clamp the housing in the vise with the axis level, bolt the gauge bar across two opposite output holes and stand the digital angle gauge on its edge (it reads against gravity from a flat face). The gauge bar is the lever bar's offcut, drilled 4.5 mm at 24 mm centres for the RS02 and the EL05 and 3.4 mm at 27 mm centres for the RS00; its screws are the gauge bar rows of `cad/out/fasteners.csv`, finger-tight only (no torque driver, at most ~0.2 N·m, never 0.35 N·m). On the EL05 the bar rests on the three drive pins and only the listed M4x12 screws (sorted to 12.0 mm or longer) go in, on their shim washers: its thread is 3 mm deep and anything longer bottoms in it. Powered: zero it, turn the output 120 degrees by hand, power-cycle, and read the reported angle against the gauge; again at -120. Unpowered, which is what every e-stop does to an arm: pull the key, turn the output a further 120 degrees by hand, key in and read against the gauge; repeat with a 30 degree turn, under one motor turn. Each reading is within 5 degrees of the gauge: the method is good to a few degrees, and an alias is a whole motor turn, 36 to 46 degrees at the output. A model that fails either way gets zero-pin holes in its arm parts before order 2, and one that fails only unpowered must also be re-zeroed after every branch cut, so `stand` has to refuse until it is: a software change to make before C6. Free-output model, on the RS00 and the EL05 as well as C4's two: with the housing clamped and the output free, `sysid.bench step --channel can0 --id <ID> --model <model> --out logs/bench/<code>_step.csv` and `sysid.fit logs/bench/<code>_step.csv --model <model>`, so no arm model reaches the arm on placeholder friction and inertia. |
| C3b | IMU bridge on the bench, order 1: the BNO085 on one ESP32-C3 by I2C, the e-stop's first NC to GPIO 4 and a second ST-22 cutoff (eight spares are bought) to GPIO 6, each pin with a 3.3 kohm pull-up to 3V3 and 100 nF to GND soldered on the SuperMini (about 1 mA through the contact; they stay on for the robot), the receiver's channel 5 to GPIO 5 through 1 kohm, or through the 1 kohm over 2 kohm divider if it meters near 5 V, and the receiver's ground to the bridge's GND (if C1 found the hub's CAN side isolated, nothing else joins them), USB to the mini PC | First measure the BNO085 breakout with calipers, before anything is soldered to it: 25.4 x 22.9 mm, its four 2.5 mm holes 20.3 x 17.8 mm apart. Print T07 from `cad/out/step/T07.step` and lay the board face down over its pocket: it drops in, and a 2 mm drill shank passes each hole into its pilot. If either fails, correct `ADAFRUIT_4754` in `cad/torso.py`, rerun `cad.export --files` and print again, before order 2. Note which edge of the board the printed X arrow points to. Then solder the header strips on the BNO085 breakout and the ESP32-C3 (the hand tools' iron): both ship loose and the jumpers need pins. Solder the two 3.3 kohm pull-ups and the two 100 nF capacitors on the SuperMini at GPIO 4 and GPIO 6. Then, before channel 5 touches GPIO 5, meter its signal against the receiver's ground with the transmitter at run and record the level: under 3.4 V, connect it through 1 kohm; near 5 V, through the 1 kohm over 2 kohm divider, which brings 5 V to 3.3 V. The ESP32-C3's pins take 3.6 V at most, and this pin carries the RC stop. Then flash `lowlevel/firmware/imu_bridge`. With the bridge plugged into the mini PC and `config/99-tk1.rules` installed (`docs/software.md`), run `udevadm info /dev/tk1-imu` and `mmcli -L`. Then `sysid.bench imu-log --imu /dev/tk1-imu --seconds 1800 --out logs/bench/imu.csv` | `udevadm info` lists `E: ID_MM_DEVICE_IGNORE=1` among the device's properties and `mmcli -L` lists no modem (if `mmcli` is not installed, neither is ModemManager, and nothing probes). Ubuntu's ModemManager opens every new ACM port and writes AT commands to it for some seconds; a second reader on this port shows as CRC drops and reopens, so a missing line is fixed before the log is taken, not explained after it. Over 30 minutes, from the line `imu-log` prints: 195 to 205 packets per second, no CRC failures, none lost by sequence, longest arrival gap under 20 ms, at least 99.9% of arrival gaps under 8 ms and no bursts; it prints PASS or FAIL for these. An arrival is a read that completed a packet, and a burst is one that completed more than two: a bridge that stalls for 45 ms and then delivers its backlog loses no packet and keeps its rate, and only these two figures show it. Tilt the board by hand about each axis: the logged quaternion turns the way the mount in `config/robot.yaml` says. The gyro, in a 10 s `imu-log` run with the board turned by hand the whole time: the gyro changed in at least 95% of packets, and after one run of a single quarter turn the two turn figures it prints, by the quaternion and by the gyro, agree within 10%. A lower share or a gyro figure far from the quaternion's means the sensor's two reports are not both reaching the sketch every period: stop and ask, because the walking policy reads the gyro. The e-stop flag follows the button and the run flag the transmitter. Cutoff 1 is read from `imu-log` too: its line counts the packets with the `cutoff 1 hot flag set`, and the CSV has a `hot` column. With the cutoff closed the 30-minute log counts none. Then, during a short `imu-log` run, warm the cutoff with the heat gun on low until it clicks, or pull its lead off GPIO 6: `hot` goes from 0 to 1 within 20 ms of that and back when it closes. Last, with the daemon not running and the cutoff open, `sysid.bench power-clear --channel can4`, which reads the bridge when run without `--no-bridge`, is refused with nothing sent, and the refusal names cutoff 1 and GPIO 6, not the e-stop; with the cutoff closed it goes through. Pull SDA during a run: record whether packets resume when it is back or the bridge needs a reset. Open and close the port 20 times (short `imu-log` runs) and watch the sequence byte for resets. From this log decide this board or another before order 2 cuts the battery tray P04. The design is I2C and nothing exists for SPI, neither firmware nor carrier: a log that fails on I2C is a stop and a question, not a switch |
| C4 | In order 1: the RS02 on ring X09 (1.0 N·m housing) with spacer X11, and the legs' spare RS03 on X01 (1.2 N·m housing). When order 2 brings ring X08 (0.35 N·m housing) and converter X12, and one RS06 with ring X07 (1.0 N·m housing) and spacer X10: the RS00 and that RS06. C4a and C4b follow | With the output free: `sysid.bench step --channel can0 --id <ID> --model <model> --out logs/bench/<code>_step.csv` and `sysid.bench sweep --channel can0 --id <ID> --model <model> --free-output --out logs/bench/<code>_sweep.csv`, then `sysid.fit logs/bench/<code>_step.csv --model <model>`. The sweep chirps about wherever the output rests, so it needs no zero first, and it stops if the measured torque passes twice the rated torque. Then fit X02 and the bar, screw the fixture down and set the block as section 5 says, zero with the bar level (`sysid.bench zero --channel can0 --id <ID>`), hang the stall torque's weights at the 200 mm line with the bar on its block, tape the thermocouple to the plate beside the housing, and run `sysid.bench hold --channel can0 --id <ID> --model <model> --torque <stall> --seconds 600 --out logs/bench/<code>_hold.csv`. Stop and recovery record, with `candump can0` logging: during a short `hold`, press the e-stop, release it, run `sysid.bench power-clear --channel can4 --no-bridge`, then `sysid.bench read-param --channel can0 --id <ID> --param CAN_TIMEOUT` and `step` again. Last, the branch side of a cut under load: with the key out, fit the tap pigtail between the board's branch socket and the bench lead's XT30 (the actuator end is an XT30(2+2) on all but the RS03, which the pigtail does not mate), with the peak-hold soldered on its flying leads and sleeved in heat-shrink so nothing bare carries the branch: a UF4007 diode from + through a 2.2 ohm 2 W wirewound or metal-oxide resistor (each time the branch switches on into the empty capacitor it carries about 21 A for 10 us, near 1 kW, which a 1/4 W film resistor may crack under) to a 4.7 uF 100 V film capacitor whose other end goes to -, and the multimeter on the capacitor's leads through the insulated test clips in MIN/MAX recording (the bridge bench and meters lines). Its time constant is 10 us, where the 10 ohm and 10 uF first chosen took 100 us; it rests at the bus less the diode's drop, up to 1.7 V at the charging current, and keeps the highest the branch side reaches, which `power-log`'s samples can miss, drooping up to 3.4 V a second into the meter's 10 Mohm and the diode's leakage, about 1 V before a MIN/MAX meter's first sample. It holds a flat or sustained rise, 100 to 150 us or longer, within about a volt. A peaked transient shorter than that, which is what a trunk's inductance makes, it reads several volts low: a 65 V spike that dies away over 50 us reads about 55 V on it. Only an oscilloscope proves such a peak under 60 V, and the bench kit has none (Neon re-check 2026-12-02, tk1-hardware-5 R5-1, tk1-hardware-6 R6-3). After the key comes out, discharge the capacitor through the 4.7 kohm 1 W resistor before unclipping. Key in and, before the hold, read the meter and the branch: the meter rests 0.3 to 1.5 V under the supply's 48.0 V, which says the resistor and the diode came through the branch's switch-on, and `read-param --param VBUS` answers, so the switch-on surge did not trip the branch; either not so is a stop. Then start a short `hold` with the weights on the bar, and press the e-stop while it holds: 0.3 s later the branch opens under the hold's current and the bar drops onto its block, where a bar dropped first has landed before the cut (Neon re-check 2026-12-02, tk1-hardware-1 F2). Then run `sysid.bench read-param --channel can0 --id <ID> --param VBUS` | `sysid.fit` prints PASS or PASS WITH NOTE. The fit's residual is under 20% of the log's own RMS torque for a plain PASS; from 20% to 40% it passes with a note that gives the unexplained torque in N·m, and you write that share in the build log, because the first real logs are what the 20% will be reset from. The fitted inertia, friction and damping are printed against the values the walking policy was trained on (`assets/policies/walk.trained_on.json`): outside the trained ranges is a FAIL on the RS03 and RS06, which only the legs use, and a note on the RS02, RS00 and EL05, to retrain before the legs. `sysid.fit` also prints the loop delay: the time from a torque step in the step log to the reported torque, to the bench's 2 ms, plus one 4 ms control period, against the 0 to 8 ms of action delay the walking policy was trained with. Longer is a note: record it, and retrain with a longer delay before the legs. Torque at speed needs a loaded test the bench kit does not have, so nothing here measures it (TKC-5). A fit that explains its log is written to `assets/actuator_models_<date>.json` whatever the verdict; the simulator does not read that file. Under 110 C at a settled temperature at the stall torque: `hold` prints the temperature, its slope over the last 2 minutes and where that is heading, the temperature plus the slope times the plate's 15-minute time constant. Ten minutes is about half way to the plate's final temperature, so if it prints `still rising`, which means heading over 110 C, run `--seconds 1800` before judging. A hold that ends on a fault or Ctrl-C still writes its log, so the temperature history up to the fault is kept, and record the plate's own temperature from the thermocouple beside the reported one. The stall torques (RS03 13, RS06 8, RS02 6, RS00 3.6 N·m; EL05 1.1 N·m is not held here: no bench adapter fits it, so C3 checks it alone and C7 loads it in the arm). During the hold, the actuator's reported torque matches the hanging weight's moment within 10%, which checks the torque constant in `spec/actuators.py`: `hold` prints the ratio with its own PASS. Rated torque is a short-term rating: `hold` refuses it for 10 minutes on the RS03, RS06 and RS00. Bus stays under 55 V, below the supply's lowest overvoltage trip, and the supply stays on when the loaded bar is dropped and caught. Run the drop twice, once straight after `power-setup` with no key-out and once after one, each onto the foam block, and check the fitted dump fuse (3 A, or 2 A if C1 stepped down) is whole after both, with `sysid.bench power-log --channel can4 --seconds 120 --out logs/power/c4_drop.csv` running: the motor bus peak says which clamp was live. Record from the stop: the fault bits in the last frames before the cut, the mode after power returns, the watchdog as read back, whether the actuator steps again with no restart, and whether the cut branch answers VBUS at all. The meter's MAX reading is under 55 V, the actuators' 60 V overvoltage level less the diode's 1.7 V, the droop before the meter samples and what the hold loses on a peak; it still passes a peak over 60 V that dies away within about 50 us, which this kit cannot see: a branch cut, which every e-stop makes, leaves the actuators on their own capacitors, away from the dump resistor, and the falling bar and the trunk's inductance must not drive them past it. Higher is a stop: an oscilloscope on the branch through the cut and a question to RobStride before C5 (Neon review 2026-12-02, C7; Neon re-check 2026-12-02, tk1-hardware-6 R6-3). If a model fails the fit or the hold twice: return it inside its window, or retrain on the measured model (`docs/software.md`) and run `sysid.fit` on the same log again, which then compares with what the new policy was trained on. EL05 output thread, at C4 before order 2 (no hold, it has no adapter): with the housing clamped and no power, run a clean M4 screw into each output hole by hand, count turns to the bottom at 0.7 mm a turn, and record each depth in `logs/bench/el05_thread.csv`. A03 and A07 are sized for 2.4 mm of engagement out of the manual's 3.0 mm with no tolerance and a screw point of up to 1.4 mm, so the arm's EL05 screw length and section 4's torque follow the recorded depth before order 2 cuts A03 and A07. Drive-side torque limit (0x700B, tk1-ctrl-16): on every model (including EL05), first run `sysid.bench limit-torque-test --channel can0 --id <ID> --model <model> --torque <limit>` (picking `--torque` different from the current 0x700B) to confirm volatile RAM write/read-back and restore (never SAVE; power-cycle before `zero` if restore ever fails — RAM echo alone does not show MIT enforcement; `zero` also verifies a 0x700B reset to spec `peak_torque` before SAVE). Then, on the models that fit the X01+X02 clamped bar (`RS02` and `RS03` in order 1; `RS00` and `RS06` when order 2 brings their adapters), test whether MIT Type 1 control actually enforces 0x700B on the clamped bar with `sysid.bench hold --clamped --channel can0 --id <ID> --model <model> --torque 4.5 --seconds 10 --drive-limit 3.0` (set `--torque` to at least `max(1.5 * L, L + 2.5 * max(0.15, 0.10 * L))` N·m within rated torque, where `L` is `--drive-limit` — i.e. `1.5 * L` for `L >= 0.75` N·m and `L + 0.375` N·m below `0.75` N·m, e.g. 4.5 and 3.0 N·m on RS02 or 13 and 5.0 N·m on RS03; writes volatile `--drive-limit`, confirms read-back, drives against the stop, restores 0x700B after STOP): passes only when `hold` prints `ENFORCED MIT 0x700B` AND the external scale/load reading tops out at `--drive-limit` within 10%. EL05 has no clamped-bar bench adapter (`cad/bench.py`), so at C4 it runs `limit-torque-test` only; any loaded EL05 MIT 0x700B enforcement check waits for C7 (in the arm) or a dedicated rear mount |
| C4a | Proof-load across the axis, on the spare RS03 and the RS02 in order 1: hip roll (RS03) and hip yaw (RS02) carry the leg's bending load through these models' own output bearings, and RobStride publishes no moment rating. Take X02 off. Lay X01 flat across two blocks at the bench edge, actuator hanging below, and clamp it down. Bolt the spacer disc (X15 on the RS03, or X16 on top of its spacer X11 on the RS02) and the lever X14 to the output with that stack's own screws from `cad/out/fasteners.csv`, the lever pointing out past the edge. The weight plates are not hung. Stack them on top of X14 over its hook hole, 250 mm from the axis, and clamp the stack to the lever with the M8 rod, a fender washer and a nyloc above the stack and the same under the lever, tight enough that no plate turns by hand: a hung stack is a pendulum at 1 to 1.8 Hz and swings inside the soak. With the axis vertical the weight pulls along it, 250 mm off it: that bends the output bearing but puts no torque about the axis on the actuator, and the soak stops if the measured torque passes the rated torque | The required step is 40 N·m on the RS03, 16.3 kg, and 20 N·m on the RS02, 8.15 kg; weigh each stack. Before loading: `sysid.bench step --channel can0 --id <ID> --model <model> --out logs/bench/proof_before.csv` and `sysid.fit logs/bench/proof_before.csv --model <model>`, and the free play, read with a known load and not a hand: stand the dial indicator's magnetic base on a cast iron weight plate set on X01 or the bench, its tip on X14's top face, and read it with the 1 kg plate (weighed) laid on the lever over the hook hole and again with it taken off, three times each. Do that with the tip 30 mm from the axis, over the spacer, and then with the tip at the lever's end beside the hook hole. Record every raw reading. Then clamp the stack on and run `sysid.bench sweep --channel can0 --id <ID> --model <model> --loaded --seconds 1800 --out logs/bench/proof_load.csv`: a 0.5 Hz soak, 0.3 rad each way about wherever the lever starts, so it needs no zero. Unclamp the stack and repeat the step, the fit and the free-play readings | No fault and no STOPPED line through the 30-minute soak. The 1 kg reading (plate on minus plate off) at the lever's end grows by less than 0.1 mm from before to after, and the fitted friction changes by less than 20%. The lever itself bends about 0.4 mm at its end under 1 kg, the same before and after, so it cancels in the difference; 0.1 mm at 250 mm is 0.4 mrad of bearing tilt, about what three readings of a 0.01 mm indicator resolve. The reading 30 mm from the axis, where the lever cannot bend, says where a change is: if the end reading grows and that one does not, look at the lever's screws before the bearing. What a pass covers: walking. In the simulated walk the hip roll bearing sees 22 N·m at the 99th percentile and 24 to 31 N·m at peak, and the hip yaw's 16 and 18 N·m, so 40 N·m and 20 N·m stand over both. What it does not cover: a 60 N shove, which peaks at 62 N·m on the hip roll, above the 40 N·m step; and wear, since the soak's 900 turns are about ten minutes of steps. It is a gross check of the bearing, not a life test. A fail, or RobStride's reply giving a rating under the leg's load, means an outboard bearing at hip yaw and hip roll before order 4 (`docs/plan.md`, risks) |
| C4b | Heat on the legs' own plates, when order 2 brings one RS06, ring X07, spacer X10 and one more L03 and L08 (L03_L and L08_L). C4 holds each model on X01, which is larger than the vendor's own test plate; in the leg the RS03 sits on L03 and the RS06 on L08, 74 cm2 of metal against the vendor's 202 cm2. Bolt the RS03 to the L03 plate and the RS06 to the L08 plate with their own screws, clamp the plate's far end between wood blocks to the bench board, fit X02 (through X10 on the RS06) and the bar, the bar's tip against a stop both ways, the thermocouple taped to the plate | `sysid.bench hold --channel can0 --id <ID> --model <model> --torque 9.5 --seconds 1800 --clamped --out logs/bench/l03_hold.csv` for the knee's walking load, then `sysid.bench hold --channel can0 --id <ID> --model <model> --torque 7.7 --seconds 1800 --clamped --out logs/bench/l08_hold.csv` for the ankle pitch's. `--clamped` is for a bar that cannot turn: no position loop, so no zero is needed and the drive applies the torque asked for wherever the stop holds the bar; it stops if the measured torque passes 1.2 times that | Both torques (knee 9.5 N·m, ankle pitch 7.7 N·m) are conservative worst-case stress holds from the pre-retrain policy — roughly 1.3x to 2x the shipped carry-retrain policy's actual simulated walk RMS (`tools.walk_eval`: knee 6.7 N·m on the 600 s continuous walk and up to 7.4 N·m carrying 0.5 kg; ankle pitch 3.5 N·m right / 4.1 N·m left on the 600 s continuous walk and 3.4 to 4.5 N·m carrying 0.5 kg; 0.00 of the supervisor's overload allowance; see section 9 and `docs/plan.md`). Each hold ends with no drive fault and no STOPPED line, prints `PASS applied torque`, and its last line says `settled`: the reported temperature plus its slope times 15 minutes is under 110 C. Record the plate temperature. Passing 9.5 and 7.7 N·m proves large thermal margin on L03 and L08. If the RS03 on L03 fails the 9.5 N·m stress hold, let the plate cool and repeat at 7.5 N·m (above the shipped policy's 7.4 N·m peak carrying RMS; record the thermal ceiling between 7.5 and 9.5 N·m). If the RS06 on L08 fails the 7.7 N·m stress hold (96% of its 8 N·m standstill rating), do not immediately block order 4 or redesign L08: let the plate cool and repeat at 4.6 N·m (above the shipped policy's 4.5 N·m peak carrying RMS) — passing 7.5 N·m on L03 and 4.6 N·m on L08 clears the shipped policy (record each thermal ceiling), while failing 7.5 N·m on L03 or 4.6 N·m on L08 means the model will overheat in the leg at the walking policy's load: retrain with a cost on that joint's torque, or give its plate more metal, before order 4. What this cannot tell: the walk's transient peaks above the standstill rating (up to ~18 N·m at the ankle in the shipped policy, brief enough to stay at 0.00 overload allowance). `hold` caps at rated torque and plays a constant, so whether the drive follows its stall table or averages heat needs a logged walk replayed against the clamped bar. That tool does not exist yet; until it does, the legs gate's rest rules (section 9) stand in for it |
| C5 | Top half on the stand, first power, then the servos. Its torso and arm harness has never carried current, and the servos run off the RSDW60G-12 that tees off the robot's own bus, so the harness is metered first and then powered tethered (section 12), where the supply limits a fault to 18.75 A. The arm trunks stay unplugged at the power board until C5a | Key out, supply off at the wall, no pack in the robot, every limb trunk unplugged at the power board: section 7's isolation check with the XT60 left mated in the board: the fuse lead's pack-side XT90, its + and - pins, to P04 and to T01, then the key socket's board-side pin and each trunk plug's + and - pins to T01, every reading over 1 Mohm (Neon re-check 2026-12-02, tk1-hardware-7 R7-2) (if C3 found the housings bonded to their negative, the + readings only). Then section 7's ground path, key out: (a) always meter the 24 V to 12 V converter's output negative (or the mini PC's USB-A ground, pin 4) to the board's BAT- (under 1 ohm confirms the converter is non-isolated); (b) if C1 found the CAN hub non-isolated, plug the mini PC's USB into the hub (hub GND pins open) and meter under 1 ohm from a hub CAN GND pin to the board's BAT-; if C1 found the CAN hub isolated, verify each wired channel's CAN GND jumper reads under 1 ohm to the board's 5 V negative (BAT-). Then tethered: the tether's XT90 into the fuse lead where the packs' series lead goes, `power_source: bench` in `config/robot.yaml`, supply on, key in, `sysid.bench power-setup --channel can4 --source bench`, then shut the mini PC down, pull the key for 5 s and put it back (section 12: the board may act on the write only after a power cycle), and run `sysid.bench power-key-cycled --channel can4`. Then the servos, the arm trunks still unplugged. Every STS3215 ships with the same id. Connect each servo alone to the adapter and run `sysid.bench servo-id --port /dev/tk1-servos --to <ID>`: neck pan 1, neck tilt 2, left gripper 3, right gripper 4. Before the first servo is connected, with the adapter alone on USB: `udevadm info /dev/tk1-servos` lists `E: ID_MM_DEVICE_IGNORE=1`, as C3b read it for the bridge; without it ModemManager's AT commands go out on the servo bus. Then with all four connected, `sysid.bench servo-scan --port /dev/tk1-servos`. Then fill `zero_counts` and `direction` in `config/robot.yaml`. Last, the empty-hand line: in Feetech's FD tool, send each gripper from open to three goals across its travel (near closed, a third and two thirds open), ten times each with nothing in the jaws, and record goal minus present position in counts (one count is 0.0015 rad); then close each on the 4 cm block and record the same | Every isolation reading is over 1 Mohm; a lower one is found and cleared before the key goes in. The 24 V to 12 V converter's output negative (and mini PC USB ground) reads under 1 ohm to BAT- (more means the converter or PC path is isolated, and the key stays out until it is replaced), and for a non-isolated hub a hub CAN GND pin reads under 1 ohm to BAT- through USB (for an isolated hub, each wired channel's CAN GND jumper reads under 1 ohm to BAT-). `sysid.bench power-read-clamp --channel can4` reads the bench setting after the key cycle. The scan finds exactly ids 1, 2, 3 and 4. Each servo reads its zero with its joint at zero. A gripper opens as its angle grows. Worst case for the 12 V rail: with both grippers commanded fully closed on a 4 cm block for 60 s and both neck servos holding, a clamp meter on the servo adapter's 12 V feed reads under 5 A, the RSDW60G-12's rating, its output stays above 11.4 V on a meter, its case stays under 80 C on the thermocouple taped to it (it shuts down at 110 C), and each servo's temperature in Feetech's FD tool (Windows only: a Windows laptop or virtual machine on the servo adapter's USB) stays under 60 C. If not, record which servo draws it and stop before C7. `GRIP_REACHED` in `lowlevel/control.py` (0.01 rad, 6.5 counts, a simulation figure until now) is at least twice the worst empty reading and under half the reading on the block; if it is not, set it so and rerun `pytest tests/test_check_2026_12_skills.py` before C7: a jaw that rests outside the line is reported as holding when it is empty. Before running the 60 s load test, shut the mini PC down and unplug its 12 V barrel plug (never hard-power-cycle Ubuntu): with the servo converter connected and the arm trunks unplugged, 20 key-ins (cold, waiting about 10 s between key-ins for input capacitors to discharge) leave its 5 A feed fuse whole; then plug the mini PC's 12 V barrel back in. The phone and the head, with TK1Face built from this branch (`brew install xcodegen && cd ios && xcodegen`, then Xcode; nothing of it has been built into an app yet): put the phone in its frame screen forward, USB-C end on the robot's left, and open TK1Face. The eyes stand upright with the caption under them and blink about every 4 s; eyes upside down mean the phone is in the frame the wrong way round, and the robot takes no pose or rear depth from it until it is turned over. On the computer, `getent hosts tk1-face.local` prints the phone's address (if not, give the phone a fixed address on the router and set `TK1_PHONE`). With the MCP server connected and one `show_face` sent, the dot at the top right is green. Send the app to the Home screen for 3 s and back: the face returns as it was. Swipe the app away and open it: the first `show_face` fails ('not answering') and the robot leaves the phone alone for 10 s; one sent 11 s later shows and the dot turns green (Neon review 2026-12-02, skills fixer's bench steps). |
| C5a | Arm joints, first motion, still tethered: every arm joint is zeroed and moved alone before the daemon runs any of them | Key out, plug the arm trunks back in, key in. First motion, before the daemon, one arm joint at a time with the arm supported and nothing within reach: `sysid.bench zero --channel <bus> --joint <code>` with the joint at its zero (a line starting `FAILED` means it did not take: run it again), then `sysid.bench nudge --channel <bus> --joint <code> --seconds 10`: 0.1 rad each way about where the joint rests, at its working gain, inside its range, under its standstill torque, stopped above 2 rad/s. Until C6 solders the stop leads at the bridge, check both stops by eye: `power-clear` takes `--no-bridge` | Each joint moves smoothly, with no fault, the way the simulation turns it; a line starting STOPPED names what to fix first |
| C6 | IMU bridge, on the stand | Solder the stop leads at the bridge in place of the bench's jumpers: the e-stop's NC 1 pair to GPIO 4 and GND, cutoff 1's pair to GPIO 6 and GND, channel 5's signal through its resistor or divider to GPIO 5 and its ground to the bridge's GND. A jumper that lifts off a pin in a moving robot reads as a stop. The 3.3 kohm pull-ups and the 100 nF capacitors from C3b stay on GPIO 4 and GPIO 6: with the leads off, each pin meters 3.3 kohm to 3V3. Then flash `lowlevel/firmware/imu_bridge`, run the daemon (tethered since C5, every arm joint zeroed and nudged at C5a) and tip the top module by hand. Read C6a's signs straight after the level trim below, before the robot first stands | First, with the daemon, the PC, the hub and the phone running: a clamp meter on channel 5's ground wire at the bridge reads under 0.1 A. More is the PC's return current sharing it: unsolder that ground at the bridge (the converter already joins the two grounds), keep the divider's lower resistor on the bridge's GND, and redo the RC loss check below (Neon re-check 2026-12-02, tk1-hardware-2 R2-2). Then: `status` tilt reads a number within 2 s of start. If it reads null the bridge is silent, not the e-stop: `status`'s fault reads `IMU bridge silent`; fix the bridge before touching the stop wiring. The link itself, read through the torso's hub for the first time: after a minute, `uv run --frozen python -m lowlevel.client status --keys imu_hz,imu_gaps,imu_crc_drops,imu_reopens,imu_arrival_gap_max_ms` shows `imu_hz` 195 to 205, `imu_gaps`, `imu_crc_drops` and `imu_reopens` at 0, and `imu_arrival_gap_max_ms` under 20: C3b's marks, which its log met alone on a PC port. The three counts and the longest gap run from the daemon's start, so read them before the unplug test below, which adds a reopen. Tilt follows the torso when tipped. Level trim: torso set level with a machinist's level on its back plate, run `uv run --frozen python -m lowlevel.client level-imu`, paste its `imu_trim:` line into `config/robot.yaml`, restart the daemon and run it again: under 0.5 degrees passes, and `status` shows `imu_trim`. A trim over 2 degrees either way is refused, by `level-imu` and by the daemon: check the torso is level, reseat the board in its carrier T07 and level again (check 2026-12-02, CRC-5). A first stand on legs falls back over its heels with 4 degrees of IMU pitch error (review 2026-12-01, TKS-6). The hold through a stop is checked at C7, once C7a has tied the camera to the hand. `emergency_stop` is true while the button is pressed, while the transmitter is off or switched to stop, and false only with the transmitter on and at run. The e-stop does not cut the servos' 12 V rail, so software stops them: standing, close a gripper on a foam block and press the e-stop mid-close. The gripper stops where it is and `set_servos` is refused until `stand` succeeds again. Stop paths: standing, press the e-stop. The arms sink under damping, `power-status` shows motor power off within 0.6 s, and `wiring_fault` stays null. Then pull the timer relay's output wire, press again: `wiring_fault` latches. Restore the wire and restart the daemon. Last, with the arms at rest, unplug the timer relay's 5 V supply: motor power goes off at once. Bridge silence: standing, unplug the bridge's USB: the arms sink under damping, the fault says `IMU bridge silent`, motor power stays on and `wiring_fault` stays null. Replug: `stand` succeeds with no restart. After an e-stop press, release it and call `stand`: the refusal says "motor power is off: the power board latched the stop", and a CAN bus fault, if one shows, is named as following from the cut, never on its own. Then `power-clear` and `stand` again. RC loss at the bridge: holding run, pull the receiver's signal wire to GPIO 5: `emergency_stop` goes true within 0.1 s and stays true. Flashing the bridge needs `rc_input.h` beside `imu_bridge.ino` |
| C6a | IMU signs, and each resistor cutoff alone | `uv run --frozen python -m lowlevel.client status --watch --keys gravity,gyro,safety,fault,resistor_hot,wiring_fault`, and `sysid.bench power-status --channel can4`, then the heat gun | Signs: the level trim passes with the board yawed 90 or 180 degrees on its mount, so check direction. Tip the top module forward about 10 degrees: `gravity[0]` reads about +0.17, and `gyro[1]` is positive while it tips. Tip it to its own left: `gravity[1]` reads about +0.17. Wrong signs or swapped axes mean the mount in `config/robot.yaml` is wrong: fix it before any walking policy sees it. Cutoffs: the two ST-22s are separate thermostats on one resistor, on separate paths, and either can open first. Standing, heat cutoff 1 alone with the heat gun (the bridge's GPIO 6) until it opens. First the robot damps and nothing is cut: within 0.1 s `resistor_hot` goes true (the daemon wants 10 packets in a row, 50 ms), the fault reads `dump resistor hot`, `safety` reads damping and `power-status` still shows motor power on. Motor power goes off 2 s after that, if the cutoff is still open, not at once: between 2 and 2.5 s on `power-status`. In the standing pose the arms already hang, so the damping shows in `status`, not in the arms; it is there for arms held out. `stand` and `power-clear` are refused while it stays hot. Let it cool: `stand` says the power board latched the stop; `power-clear`, then `stand`. Then, still standing with the arms hanging, heat cutoff 2 alone (the timer relay's trigger loop): nothing damps first, so the arms go limp at the cut; the hardware loop cuts motor power by itself, `resistor_hot` stays false, and once it cools recovery is the recovery table's e-stop row. Record for each what `status` and `stand` said and what recovery took. Both end with `wiring_fault` null |
| C7 | Top half on the stand, tethered from C5 to the end of the 30-minute session; the packs go in last | Daemon `--real` (it reports `stand`), `stand`. Then, with nothing under the hands and no MCP client connected, `uv run --frozen python -m skills.check reach --x 0.25 --y 0.13 --z 0.10` and `uv run --frozen python -m skills.check reach --x 0.28 --y -0.15 --z 0.10`: each opens that side's hand, brings it down from 14 cm above the point until the middle of the fixed jaw's end is on it, prints where the arm's own joint readings put that end, waits for Enter and goes back up. Then the cameras, in an SSH session as `robot`, because that is how the MCP server reaches them: a desk login is handed the devices by its seat, an SSH session has them only through the `video` and `audio` groups (`docs/software.md`). Run `lsusb -t` and `ls -l /dev/v4l/by-path/`. The numbers in `/dev/video0` go out in the order devices appear and the RealSense takes several, so create `config/stereo.yaml` (it is per-machine, not tracked in `config/`; do not leave it empty) and put `devices:` in `config/stereo.yaml` mapping `stereo`, `left_wrist` and `right_wrist` to each UVC camera's `/dev/v4l/by-path/...-video-index0` path (for example `devices: {stereo: /dev/v4l/by-path/..., left_wrist: /dev/v4l/by-path/..., right_wrist: /dev/v4l/by-path/...}`); the wrist cameras are one model and only their hub ports tell them apart, so label the two ports. Then `uv run --frozen python -m skills.check look --out logs/check`, which opens every camera in one process as the MCP server does, and once more with a hand over the left wrist's lens. Then `arecord -l` and `aplay -l`. Then C7a, which ties the camera to the hand before any pick. Then the MCP server and a model driving it. Then, with a foam block held by a `pick`, press the e-stop: that gripper keeps its squeeze and the block stays held (TKC-8). Nothing opens it while the robot is stopped: release the stop, `stand` and `release`, or stop the daemon and pull the key, which cuts the servos' 12 V rail and lets the jaws go (check 2026-12-02, CRC-4). Then the 30-minute session, still tethered (section 12), with `sysid.bench power-log --channel can4 --seconds 1800 --out logs/power/tethered.csv` running beside the daemon. Before that session, tape the thermocouple's bead to the RealSense's case, as near its back as the shell allows. The camera's own temperatures can be read only by the process that streams it, so when the 30 minutes end, stop the MCP server and within 10 s run `.venv/bin/python -c "import pyrealsense2 as rs; p = rs.pipeline(); s = p.start().get_device().first_depth_sensor(); print(s.get_option(rs.option.asic_temperature), s.get_option(rs.option.projector_temperature)); p.stop()"`. Last, standing with both arms held out, unplug one arm's trunk at the CAN hub and read `status`. Then the frozen daemon, standing with both arms held about 30 degrees out over foam and nothing within reach (released from level they swing down undamped at about 4 m/s): start `candump -L can2 can3 > logs/power/c7_freeze.log`, film both arms at 240 fps with the terminal in frame, run `kill -STOP $(pgrep -f lowlevel.daemon)`, wait 5 s, run `kill -CONT $(pgrep -f lowlevel.daemon)`, then `status` and `stand`. Then, still tethered (48.0 V bench supply, before the packs go in), run the 10-actuator dump-fuse pre-charge gate: stop the daemon, shut the mini PC down and unplug its 12 V barrel plug (leaving all 10 arm actuators plugged in, e-stop released, transmitter on and at RUN), and perform 10 cold key-ins spaced about 10 s apart using C1's recorded power-up switch order (toggling channel 5 STOP then RUN if C1 found the RC relay boot-protected; powering the mini PC from its own adapter if C1 needs `sysid.bench power-clear --channel can4 --no-bridge` after each key-in), confirming the branches energize within about 3 s via `sysid.bench power-status --channel can4` or C4's insulated XT30 tap pigtail fitted key-out on an open leg branch socket (never probe bare XT30 pins by hand, and never probe bare pins once the packs are installed) with a clamp meter on a dump-resistor lead. Last, the packs, with the daemon stopped, the mini PC shut down, the key out and the supply off at the wall: unplug the tether, record section 11's arrival checks in `logs/power/packs.csv`, fit the Class T pack fuse in the fuse lead and snap its cover, LFT30060FBC, over both lugs (the pack-side lug is live, with no fuse ahead of it, whenever a pack is in), and confirm the servo feed's fuse is the one the owner chose against the packs' fault current (section 11): with the 5 A MINI still in it, stop here, because the packs do not go in until that fuse is fitted (Neon re-check 2026-12-02, tk1-hardware-5 R5-3). Then, after that wiring and as the last step before the packs, section 7's isolation check again, with the key out, both fuses fitted, the XT60 left mated in the board and every limb trunk unplugged: the fuse lead's pack-side XT90, its + and - pins, to P04 and to T01, which reads the Class T block's lugs and the key socket's pack side; then the key socket's board-side pin, its one + contact (the key breaks only the + side, so the XT90's - pin has already read the board's BAT- and the servo converter's tee), which with the XT60 mated reads the lead to the board, the servo feed's fuse holder and the board's BAT+, and every trunk plug's + and - pins, to T01; every reading over 1 Mohm. With the key out the board's BAT+ is cut off from the Class T block, so it alone read a strand from the block to P04 as open, and unplugging the XT60 to reach it leaves the servo feed's holder out of the reading (Neon re-check 2026-12-02, tk1-hardware-1 F6, tk1-hardware-5 R5-2, tk1-hardware-6 R6-5). Set `power_source: pack` in `config/robot.yaml`, put the packs in and do section 12's key cycle before the first session on them. C7b's pack-alarm run is that first session | Arms reach where they are sent within 1 cm: both `skills.check reach` runs end in `PASS`, and the line above it gives the distance in mm, with every arm joint's sent and read angle to say which joint fell short. Cameras, over SSH: `lsusb -t` shows the RealSense and the stereo camera on the mini PC's own ports and both wrist cameras under the hub, as in the wiring drawing (section 7). `look` prints six lines and none says `FAILED`: `depth`, `head`, `eye_right`, `left_wrist` and `right_wrist` at 640 x 480, and `rear`, and the six photos in `logs/check` show what each camera faces. With the lens covered only `left_wrist`'s brightness falls, to under a quarter of what it was; if `right_wrist`'s falls instead, swap the two paths. A line ending `returned no frame` that works at the desk is the missing group: log out and in after `usermod`. One on the second wrist camera alone, with `No space left on device` in `dmesg`, is the hub's one USB 2 upstream out of room for two cameras and the speakerphone: stop and ask, because the cure is a change of port in section 7, not a retry. A line that says a camera `delivers` another size means it does not offer MJPEG at the size asked for: record `v4l2-ctl --list-formats-ext -d <path>` (package `v4l-utils`) and stop. `arecord -l` and `aplay -l` each list the speakerphone. "Pick up the red block and put it on the green pad" succeeds 7 times in 10. The phone shows the face the model asks for, and `look("rear")` shows the room behind. A look shows the scene as it is now: have the model `look` at `left_wrist`, cover the lens, and `look` again at once. The second photo is dark; one that still shows the room is a frame queued since the first look. Tethered, a 30-minute pick-and-place session runs off the bench supply: the log's input never falls below 43.2 V, the stand threshold, neither voltage rises above 55 V when the arms brake, no power board fault appears, and the supply never trips. Keep the log: its mean and peak current are the top half's first measured draw. With the trunk pulled, `status` says `damping` within 0.1 s and its fault names that arm's CAN bus or joints, `loop_error` stays null and the daemon keeps answering. The other arm lowers slowly under damping. With the cable out, `stand` is refused and names that arm's joints; with it back, `stand` succeeds with no daemon restart and every arm joint reports enabled. If `stand` names an actuator fault instead, record the fault bits and restart the daemon. Hold the unplugged arm: its actuators go limp on their own watchdog. With the daemon running and the robot standing, unplug can4: within 3 s `status` says `damping` with a fault naming lost power board telemetry, and `stand` is refused until it is back. Mid-reach, the model calls `stop`: the arms damp, the gripper holds, the running skill ends, and `stand` recovers. With everything running, a clamp meter on one conductor of the power board's 5 V lead reads under 0.5 A: only the stop chain is on it (section 7). Record it. Then on the channel 5 lead's ground wire at the bridge, again with every camera streaming, if C6 left it soldered: under 0.1 A. More is the PC's return current sharing it: unsolder that ground at the bridge (the converter already joins the two grounds), keep the divider's lower resistor on the bridge's GND, and redo C6's RC loss check (Neon review 2026-12-02, M15). Over the 30-minute session, `status` keeps `loop_overruns`, `log_dropped_chunks` and `tick_gaps_over_20ms` unchanged, `log_error` null and `power_board.faults` empty. The IMU bridge shares the hub with the cameras, the servo adapter and the speakerphone, so read its link over the same session with every camera open (one `look` at each first): `imu_hz` stays 195 to 205, `imu_gaps`, `imu_crc_drops` and `imu_reopens` end where they started, and `imu_arrival_gap_max_ms` ends under 20. A count that rose, or a longer gap, is the hub or its 5 V and not the bridge that passed C3b alone: stop and ask before the legs, where the walking policy balances on this link. Camera heat: the RealSense sits in a closed PA12 shell on a printed rib, where its datasheet asks for an aluminium bracket (337029-017 revision 023, section 3.8.2.2). At the end of the session the thermocouple on its case reads under 50 C, the datasheet's limit for the back of the case (Table 3-55), and of the two readings the command prints, in C, the second, the projector's, is under 55, which is 5 under the 60 at which the camera halves its laser (Table 3-26), and the first, the ASIC's, is under 80, 5 under the 85 its vision processor's case may reach (Table 7-11). Record all three with the room's temperature, and whether the command ran as written. One over is a stop and a question: the cure is a metal path behind the camera or vents, both a change to H02, not a shorter session. Frozen daemon: the log holds no frame from the host between the two kills, and on the video every arm joint goes limp within 0.15 s (36 frames) of the prompt returning from `kill -STOP`: the actuators' CAN watchdog is 0.1 s, the last command left up to one control period before the kill, and an arm takes a few frames to move visibly, so a correct robot reads 0.11 to 0.14 s. The direct proof is in the log: after `kill -CONT`, the first feedback frame from every arm joint shows reset mode, not run. A joint that holds longer than 0.15 s, or still reports run, has the wrong watchdog: stop and read its 0x7028 with `sysid.bench read-param --channel <bus> --id <ID> --param CAN_TIMEOUT`. After `kill -CONT`, `status` says `damping` with a fault the gap explains (no command, no feedback, or power board telemetry), `loop_error` stays null, `power_board.restarts` may rise by one (the board monitor sends its setup again after any silence or detected restart/reversion), and `stand` succeeds with no daemon restart, after at most one waking answer, with every arm joint enabled. Blocked arm: hold a foam block in the path of a `skills.check reach` mid-move: within 1 s `status` says `damping`, the fault names the joint and says `blocked`, and `stand` recovers once the block is out (review 2026-12-01, TKC-1). Then a full-speed `skills.check reach` with a 0.5 kg weight in the hand: no trip; in simulation the elbow's lag reaches its threshold in ordinary moves, so this is the case that would trip falsely (check 2026-12-02, CRC-8). Cameras, with one MCP server running (only one process at a time may open the RealSense): call `look('depth')`, unplug the RealSense's USB for 5 s and plug it back: the next look fails naming the depth camera and one 5 s later returns a picture. Send `look('depth')` and `look('head')` concurrently from that single MCP client (or from two threads in one Python process sharing `mcp_server.server.robot()`): both return. Unplug the left wrist camera and call `look('left_wrist')`: it fails naming that camera, and `look('depth')` straight after returns at once; plugged back, the next `look('left_wrist')` returns a picture. With `uv run --frozen python -m skills.check phone-track --seconds 30` running in a second session, have the model call `look('rear')` five times in a row: the face keeps blinking, every photo comes back, and phone-track prints a pose every 0.5 s throughout. At the end of the 30-minute tethered session read the phone's status with `uv run --frozen python -c "import os; from skills.phone import Phone; print(Phone(os.environ.get('TK1_PHONE', 'tk1-face.local')).status())"`: its `thermal` field reads nominal or fair; serious or critical is a stop and a question. Close in across the chest, `uv run --frozen python -m skills.check reach --side left --x 0.20 --y 0.04 --z 0.10` and `uv run --frozen python -m skills.check reach --side left --x 0.25 --y 0.04 --z 0.15`, then the same on the right with `--side right` and y negated: each either refuses or holds with the elbow swung out and a finger's width between the arm and the side pans, never touching them (the arm's torso check now uses the chassis grown by the links' radii; Neon re-check 2026-12-02, tk1-skills-3 F2). Dump-fuse pre-charge on 10 actuators (tethered on the 48.0 V bench supply before fitting the packs; mini PC shut down and unplugged at its 12 V barrel, all 10 arm actuators plugged in, e-stop released, transmitter on and at RUN): follow C1's recorded power-up switch order on each key-in (toggle channel 5 STOP then RUN after key-in if C1 found the RC relay boot-protected). If C1 found the board latches during the receiver's link time and `power-clear` restores it, keep the mini PC unplugged from the robot's 12 V barrel, power it from its own adapter (as in section 2's BIOS check, temporarily jumpering can4's GND pin to the board's 5 V negative if the hub's GND pins are open per section 7, and removing that jumper before reconnecting the PC's 12 V barrel), and run `sysid.bench power-clear --channel can4 --no-bridge` after each key-in once COM-NO closes; if C1 found an unrecoverable boot latch, record that this configuration cannot run the test until C1's two-stage power-up ahead of the key is fitted. Verify that the actuator branches actually came on (energized) within about 3 s on every key-in by confirming `motor_power_on=True` and bus voltage via `sysid.bench power-status --channel can4` when the PC is on its own adapter, or by metering bus voltage at an open leg branch XT30 through C4's insulated XT30 tap pigtail fitted key-out (discharging C4's peak-hold capacitor through the 4.7 kohm resistor between key-ins if still soldered on its leads; never probe bare XT30 pins by hand, and never probe bare pins with the packs in); a key-in whose branches stayed off does not count toward the 10. Wait about 10 s between key-ins: 10 cold key-ins leave the dump fuse whole, and the clamp meter on a dump-resistor lead records whether the board pre-charges the branches or switches them hard after 1 s (note: full 50.4 V packs put (50.4/48.0)^2 = 1.10x the pre-charge I2t per actuator of this 48.0 V tethered qualification; if the fitted dump fuse opens here, stop — never refit a rating that already failed C1, such as putting back a 3 A fuse after a 2 A step-down; treat it as an owner decision such as a pre-charge NTC or a different resistor/fuse combination, and any change of dump-fuse rating or type goes back to the bench to repeat C1's 20 key-ins, 52 V opening test within 60 s, and 47.5 V opening test within 2 minutes with the plate under 100 C before keying on packs). |
| C7a | Camera to hand, before the first `pick`. The gate is 7 picks in 10 and the jaws clear the object by 8 mm a side, so the camera, the neck and the arm are measured apart first | Neck zero, redoing C5's with a gauge: zero the digital angle gauge on the top plate T02, then set the tilt servo's `zero_counts` where the RealSense's flat front face reads 65.0 degrees to it, leaning forward at the top so the lens looks down: the camera is pitched 25.0 degrees down in the head (`depth_pitch` in `spec.robot`), and `locate` adds that pitch to the head's tilt. The gauge reads 65.0 leaning either way, so look which. Zeroed at 90.0 the head sits 25 degrees nose-up and every `locate` at 0.5 m lands 0.23 m off. The pitch is a printed rib's angle that nobody has measured: this zero takes any error in it out of `locate`. Set pan's where a straightedge across that face is parallel to T02's front edge, equal ruler readings at both ends. Run `rs-enumerate-devices -c` (Intel's tool, from `librealsense2-utils`): it prints the camera's USB type, its depth-to-colour extrinsic and each stream's field of view: write down the colour stream's vertical one at 640 x 480, which the simulation renders as 42.5 degrees (review 2026-12-01, TKS-7). Tape three paper crosses on the table, at measured positions in the robot's frame (tape measure and square from S01's front edge and centre line), spread over the reach, and stand the red block on each in turn. With no MCP client connected (one process at a time streams the cameras), `uv run --frozen python -m skills.check look --camera depth --out logs/check` saves the depth camera's photo; read the pixel of the block's top centre off it in an image viewer and give it to `uv run --frozen python -m skills.check locate --u <u> --v <v>`. Then, the block removed, `uv run --frozen python -m skills.check reach --x <x> --y <y> --z <z>` for each cross: x and y are the cross's measured position, and z is the table top's height above the floor, less 0.495 m (the height every lower module holds the robot's frame at, `working_height` in `spec.robot`), plus 0.04. The open hand comes down from above and stops with the middle of the fixed jaw's end 40 mm over the cross. Stand a square on the cross, measure across to the jaw's end and up to it, then press Enter and the hand goes back up | The link is USB 3. The extrinsic's sideways translation, about 15 mm, added to the left imager's 17.5 mm, agrees with `spec.robot`'s `depth_left` (32.5 mm) within 3 mm, on the side the shell holds the camera; if not, correct `depth_left` before going on. `locate` puts each cross within 10 mm of its measured position. The middle of the fixed jaw's end is within 10 mm of the point 40 mm above each cross, and each `reach` prints `PASS` (the joints themselves arrived within 1 cm; a `FAIL` there is an arm joint, named by its sent and read angles, not a zero). Record all six residuals: a miss in `locate` alone is the neck zero or the camera offset, a miss in the reach alone is an arm zero, and the same miss in both is the table measurement |
| C7b | The EL05's torque scale, in the arm: its manual gives 6 N·m in the frame text and 5.5 N·m in the sample code, and no bench adapter holds it. Use a pose where gravity acts about the arm yaw axis: shoulder pitch -1.57 (upper arm forward and level), elbow -1.57, arm yaw 1.30 (well clear of its 1.57 limit so it can be approached from both 1.10 and 1.50 rad without hitting the stop or lagging into the blocked-arm trip; sin(1.30) = 0.964) | With the daemon standing (`lowlevel.client stand`), command the pose via `TcpLink` `set_arms` — e.g. `uv run --frozen python -c "from lowlevel import client; client.TcpLink().call('set_arms', angles={'left_shoulder_pitch': -1.57, 'left_elbow': -1.57, 'left_arm_yaw': 1.30})"` (approaching `left_arm_yaw` once from 1.10 and once from 1.50 rad so static friction cancels, and returning to 0 afterwards) — bare (with `set_payload` at 0.0 kg) and then with 0.5 kg in the gripper after calling `uv run --frozen python -c "from lowlevel import client; client.TcpLink().call('set_payload', side='left', kg=0.5)"` so gravity feed-forward holds `left_arm_yaw` at 1.30 rad without sagging toward the +1.57 rad stop (resetting `set_payload` to `kg=0.0` afterwards), each for under 30 s (2.05 N·m is allowed about 90 s), reading `left_arm_yaw`'s torque in `uv run --frozen python -m lowlevel.client status --keys joints` | Loading the gripper changes the arm yaw torque by 0.5 x 9.81 x 0.265 = 1.30 N·m (1.25 N·m at 1.30 rad) within 5%. Because the driver decodes CAN feedback with `spec/actuators.py`'s 6.0 N·m scale, firmware that encodes with 5.5 N·m reads 6.0/5.5 = 9% high (about 1.37 N·m at 1.30 rad): if it reads ~9% high, change `EL05.can.torque` to 5.5 in `spec/actuators.py` and rerun (confirming the reading then lands within 5% of 1.25 N·m). Also at C7, the pack alarms: one run on balanced packs down to the daemon's 40.8 V damped stop ends without either alarm sounding (section 11) |
| C8 | Wheeled base, if built | Before the wheel trunks first carry current, key out and the trunks unplugged at the board: section 7's isolation check on them, each plug's + and - pins to T01 and to the wheeled base's own chassis plates, every reading over 1 Mohm. Set `lower: wheels` in `config/robot.yaml`, start the daemon with `sudo systemctl start tk1-daemon` (it reports `wheels` and writes `0x8001` from `stand` 20 A to `wheels` 40 A; avoid typing `--real` in a shell, which is refused real-time scheduling), and while `TRIP_NEEDS_KEY_CYCLE` is `True` always stop the daemon, shut the mini PC down, pull the XT90-S key for 5 s, key back in (toggle channel 5 STOP then RUN if C1 found the RC relay boot-protected), run `sysid.bench power-key-cycled --channel can4`, and restart `tk1-daemon` so `power_board.key_cycle_owed` reads `null` (no write pending in the record; section 12) | Drives 3 m and back on the floor within 10 cm. A trip at full speed coasts to a stop |
| C9 | One leg on the leg hanger plate in the hoist, then both legs in the hoist. The daemon runs only with both legs answering (a partly answering legs module is a wiring fault), so the single leg is checked joint by joint with the bench tools | Before the leg harness first carries current, key out and every trunk unplugged at the power board: section 7's isolation check on the leg trunks, every reading over 1 Mohm: with one leg on the hanger plate, whose plywood holds the pelvis apart from T01, each plug's + and - pins to P02 and to the leg's own plates; once the second leg is on and the top module stands on P02, again on both leg trunks to T01 and to P02, before the key goes in for both legs (Neon re-check 2026-12-02, tk1-hardware-1 F5). Section 12 keeps legs off the tether, so they are first powered from the packs, where only that check and the board's trip stand between a pinched lead and 2.2 kA: never skip it. One leg, each joint free in the hoist (plug in only that leg's trunk at the power board, leaving both arm trunks and the second leg branch unplugged — this strictly lowers pre-charge energy vs leaving both arm trunks plugged in alongside one leg, though actuator-count scaling `(6/10) x (50.4/48.0)^2 = 0.66x` vs `1.76x` is only a rough equal-capacitance lower-bound proxy because RobStride does not publish per-model DC-link capacitance and one leg's larger RS03/RS06/RS02 drives carry 2.06x the summed peak torque and 1.29x the mass of C7's 10 arm actuators; so before reconnecting the mini PC for one-leg `zero`/`nudge`, run a cold key-in dump-fuse check with the mini PC shut down and unplugged at its 12 V barrel and only that leg trunk connected to confirm the branch energizes and the dump fuse stays whole, or if both legs are already assembled, run the 22-actuator dump-fuse gate below first): `sysid.bench zero --channel <bus> --joint <code>` with its zero pin or gauge in (for hip yaw through the 23/32 in. plywood leg hanger plate, use the dedicated 40 mm hip-yaw zero pin from `cad/out/fasteners.csv` so >= 7.7 mm protrudes above the plywood to grip even at ISO 2338 -0.5 mm tolerance; the 20 mm leg zero pin sits 11.8 mm below the top of the plywood when seated in L01 and cannot be gripped from above); take the pin or gauge out before any motion, then `sysid.bench nudge --channel <bus> --joint <code> --seconds 10`. Both legs: the second isolation check above first, then with all 22 actuators plugged in in the hoist (before zeroing, nudging, starting the daemon, standing, or walking), run the 22-actuator dump-fuse pre-charge gate: shut the mini PC down and unplug its 12 V barrel plug (e-stop released, transmitter on and at RUN), perform 10 cold key-ins spaced about 10 s apart using C1's recorded power-up switch order (toggling channel 5 STOP then RUN if C1 found the RC relay boot-protected; powering the mini PC from its own adapter if C1 needs `sysid.bench power-clear --channel can4 --no-bridge`), confirming the branches energize within about 3 s via `sysid.bench power-status --channel can4` or C4's insulated XT30 tap pigtail fitted key-out (never probing bare pins with the packs in) with a clamp meter on a dump-resistor lead. Once all 10 cold key-ins pass, reconnect the mini PC's 12 V barrel, zero every joint (section 6) and run the same `sysid.bench nudge --channel <bus> --joint <code> --seconds 10` on each of the second leg's joints (a mirrored leg carries its own sign errors), set `lower: legs` in `config/robot.yaml`, then `sudo cp config/tk1-daemon-harness.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl start tk1-daemon-harness` (the daemon with `--harness`, which ignores tilt, under the daemon unit's own real-time limits; a daemon typed into a shell is refused real-time scheduling, and `--no-realtime` would test a loop the robot never runs), while `TRIP_NEEDS_KEY_CYCLE` is `True` (switching from the stand's 20 A trip to the legs' 40 A trip writes `0x8001`, and the board may still enforce 20 A until power-cycled), always stop `tk1-daemon-harness`, shut the mini PC down, pull the XT90-S key for 5 s, key back in (toggling channel 5 STOP then RUN if C1 found the RC relay boot-protected), run `sysid.bench power-key-cycled --channel can4`, and restart `tk1-daemon-harness` unconditionally per section 12, then check that `status` shows `scheduling.error` null and `power_board.key_cycle_owed` null (no write pending in the record) before standing or walking, then C9a's signs and level trim with the robot hanging in the hoist, then `stand`, then, logged in as `robot`, `sudo -k; sudo -n true` must fail with "a password is required" (a `robot` user with passwordless sudo can arm walking from any login), then at the robot `uv run --frozen python -m lowlevel.client arm-walk --minutes 30`, which asks for the sudo password (walking on legs is refused until an operator arms it, at most 60 minutes; any trip or stop ends the arming, so arm after `stand`; `--minutes 0` ends it; `status` shows `walk_armed_until` in Unix time and `walk_not_armed` says why an arming does not count), then `walk`. Then, still on `tk1-daemon-harness` and standing with the feet clear of the floor in the hoist, the frozen-daemon check as in C7, with `candump -L can0 can1 > logs/power/c9_freeze.log`. Before anyone unclips the robot from the hoist, `arm-walk --minutes 0`. Stop it with `sudo systemctl stop tk1-daemon-harness` before the feet go on the floor, and use `tk1-daemon` from then on; a daemon started again starts disarmed | Each leg: each joint moves 0.1 rad each way smoothly with no fault and no STOPPED line, and its direction matches the simulation. Each joint moves the way the simulation does. Dump-fuse pre-charge on all 22 actuators (before starting the daemon, standing, or walking; mini PC shut down and unplugged at its 12 V barrel, robot hanging in the hoist with all 22 actuators plugged in, e-stop released, transmitter on and at RUN): follow C1's recorded power-up switch order on each key-in (toggle channel 5 STOP then RUN after key-in if C1 found the RC relay boot-protected). If C1 found the board latches during the receiver's link time and `power-clear` restores it, keep the mini PC unplugged from the robot's 12 V barrel, power it from its own adapter (as in section 2's BIOS check, temporarily jumpering can4's GND pin to the board's 5 V negative if the hub's GND pins are open per section 7, and removing that jumper before reconnecting the PC's 12 V barrel), and run `sysid.bench power-clear --channel can4 --no-bridge` after each key-in once COM-NO closes; if C1 found an unrecoverable boot latch, record that this configuration cannot run the test until C1's two-stage power-up ahead of the key is fitted. Verify that the actuator branches actually came on (energized) within about 3 s on every key-in by confirming `motor_power_on=True` and bus voltage via `sysid.bench power-status --channel can4` when the PC is on its own adapter, or by metering bus voltage at one branch XT30 through C4's insulated XT30 tap pigtail fitted key-out (discharging C4's peak-hold capacitor through the 4.7 kohm resistor between key-ins if still soldered on its leads, and never probing bare pins with the packs in); a key-in whose branches stayed off does not count toward the 10. Wait about 10 s between key-ins: 10 cold key-ins leave the dump fuse whole, and the clamp meter on a dump-resistor lead records the pre-charge pulse (full 50.4 V packs put (50.4/48.0)^2 = 1.10x the pre-charge I2t for the same capacitance — a 2.43x equal-capacitance lower-bound proxy across 22 actuators vs C7's 10-actuator 48.0 V qualification, and higher in practice because RobStride does not publish per-model DC-link capacitance and the legs carry larger RS03/RS06/RS02 drives, so this 10-key-in cold check with all 22 actuators connected is the decisive qualification; if the fitted dump fuse opens or fatigues under the full 22-actuator capacitance, stop — never refit a rating that already failed C1, and treat it as an owner decision such as a pre-charge NTC or a different resistor/fuse combination; any change of dump-fuse rating or type goes back to the bench to repeat C1's 20 key-ins, 52 V opening test within 60 s, and 47.5 V opening test within 2 minutes with the plate under 100 C before keying on packs). Standing on the floor with the rope slack, the size of every leg joint's torque in `status` is inside the `from` and `to` that `python -m tools.torque_check` prints for it in its standing case (the stand hold's own pose on a rigid model, give or take the larger of 1 N·m and 25%; the `held` column is the worst of every held pose, the arms' too, and is not the figure), and left and right agree within the larger of 20% and 0.5 N·m. Nothing commands a squat, so none is asked for. Phone tracking: with the robot hanging just clear of the floor and the daemon running, start `uv run --frozen python -m skills.check phone-track --seconds 60` and roll the hoist 0.5 m forward by hand along a tape measure. It prints the base's displacement from its first reading twice a second, and its last line agrees with the tape within 2 cm, with `ahead` positive, `left` and the turn near zero and no reading without a pose, which proves the ARKit axes and the camera offset in `spec.robot.PHONE`. A line that says `no pose` gives the phone's reason (tracking limited, a frame too old, no answer): `walk_to` steers by dead reckoning through every such reading. `walk_to` on bare floor with the cameras live and the hoist rope slack: in an SSH session as `robot`, `uv run --frozen python -c "from mcp_server.server import robot; print(robot().walk_to(1.5))"` three times; each prints `ok=True` and `walked 1.50 m`. On bare floor, `the floor ahead is out of the depth camera's view` or `something is … ahead of its toes` is a fail to record, with `servos` from `status` (`neck_tilt` must read within 0.02 rad of 0.6). Measure each walk with a tape from heel to heel: without the phone the simulated gait travels 1.07 m per metre of speed commanded, which `GAIT_FORWARD` in `skills/robot.py` counts; divide the taped distance of three 2 m walks made without the phone by what walk_to reported, multiply `GAIT_FORWARD` by that ratio, set it, and record the figure here (check 2026-12-02, CRS-2, CRS-5). Then the coast, with `GAIT_FORWARD` set and the phone tracking, the hoist rope slack and 1 m clear ahead: `uv run --frozen python -m skills.check coast --speed 0.3`, `--speed 0.2` and `--speed 0.1`, twice each. Each walks ahead for 2 s on the phone's pose (it does not start without one, and stops the legs if the pose is lost), stops sending as a stalled walk does, and prints the furthest the phone saw the base walk on after the daemon's 0.5 s velocity hold ran out, against `COAST` in `skills/robot.py` (0.08 m now; the simulated gait goes 1.4 to 7.0 cm, finishing its step, by where in it the hold ends, at any of those speeds). It ends with the robot standing. A line that says `FAIL: set COAST` names the figure: set `COAST` to the largest of the six and record it here. walk_to allows a phone read that stalls the rest of the velocity hold plus that coast before it takes the next pose for a jump, so a coast longer than `COAST` stops honest walks after a stall; taped from a standstill, the walk's slow start hides the coast, and read where the legs rest, a rock back as they stand hides half of it (Neon re-check 2026-12-02, tk1-skills-10 F2, tk1-skills-12 F2, tk1-skills-13 F2). Walks 5 m ten times with the hoist rope slack. After every walk, read `settle_last` from `uv run --frozen python -m lowlevel.client status` and record it: the seconds from the last velocity command to the stand hold, 1.0 s of zero command plus however long the legs took to come still (every leg joint under 1 rad/s for 40 ms). Pass: every one under 3 s, the supervisor's limit (`still_timeout`); the simulation takes 1.0 to 1.8 s, so record the longest as the number the real legs need. A `stand` that answers `the legs did not come still within 3 s` is a fail to record, not to retry past: the robot is left stepping in place on the walking policy with the hoist rope slack, so take its weight on the hoist before `stop`. Connector heat: nothing but the board's total trip guards a single limb trunk, which on legs can carry up to 40 A with nothing opening, so after the first walk and again within a minute of the tenth, hold the K-type probe against the plastic housings only, never a pin or a solder cup with the packs in, of both leg trunks' XT30s at the power board and of the board's XT60 BAT plug: each under 30 C above the room, the rise a connector's current rating is set by. Record all three each time (also spot-check the two waist XT30(2+2) disconnects and the XT90-S power key housing under the same 30 C rise limit). Over it is a stop before more walking: per-branch fuses that break the packs' fault current are the owner's decision (section 11; Neon review 2026-12-02, M15). Also record `overload` (each joint's share of its overload allowance) after every lap: `walk` refuses to start while any joint is above 0.5 and says how many seconds to stand first, and the supervisor damps the robot at 0.8. The IMU link, over the ten walks, as in C7: `imu_hz` stays 195 to 205, `imu_gaps`, `imu_crc_drops` and `imu_reopens` end where they started, and `imu_arrival_gap_max_ms` ends under 20. Here the policy balances on this link, and the supervisor damps the robot when its newest sample is 50 ms old. Frozen daemon, as in C7: every leg joint goes limp within 0.15 s of `kill -STOP`, and after `kill -CONT` `stand` recovers with no daemon restart. Run it with the feet clear of the floor, never standing on them. Before the first walk_to on legs, standing in the hoist where it will walk (with no MCP client holding the RealSense): level the head (`uv run --frozen python -c "from mcp_server.server import robot; print(robot().point_head(0.0, -25.0))"`, `skills.robot.LEVEL_TILT`) and measure the share of unread depth pixels (0 in raw z16 / NaN or <=0 in metres) facing each way it will walk with `uv run --frozen python -c "import numpy as np; from skills.vision import RealCameras; c = RealCameras(); d, _ = c.depth(); c.close(); bad = ~(np.isfinite(d) & (d > 0)); print(f'all={bad.mean():.2f} upper={bad[:d.shape[0]//2].mean():.2f}')"`; walk_to refuses over half, so note any direction over 0.3 (glass, a dark wall, sunlight, a room deeper than the camera reads) and walk only where it reads under 0.3, or close the blind. No phone-track line says `upside down`. During a phone-track run in the hoist, send the app to the Home screen for 3 s and back: the lines say `no pose` while it is away and for up to about 10 s after, then go on within 2 cm of where they were; a line saying `restarted` means ARKit began a new world: record it and start phone-track again. A walk_to that says the phone's tracking jumped, or that it stopped past its goal, is that relocalizing: record it beside the phone-track lines (Neon review 2026-12-02, skills fixer's bench steps; re-check tk1-skills-1 F1). |
| C9a | IMU signs on legs, before the first `stand`: the policy reads pitch and roll from them, and swapped or negated axes look like a policy that does not transfer | As C6a's first half, with the robot hanging in the hoist: tip it forward by hand, then to its left | `gravity[0]` about +0.17 and `gyro[1]` positive tipping forward; `gravity[1]` about +0.17 tipped to its left. Do not call `stand` until both read right. Then, hanging plumb, `lowlevel.client level-imu` reads under 0.5 degrees; if not, re-trim as at C6 before the first `stand` |

The robot comes alive only by hand: the daemon never starts at boot.

`status`, `stand`, `stop` and `walk` in this section are the operator client talking to the running daemon:

```sh
uv run --frozen python -m lowlevel.client status
uv run --frozen python -m lowlevel.client status --watch --keys safety,fault,loop_overruns,log_dropped_chunks
uv run --frozen python -m lowlevel.client stand
uv run --frozen python -m lowlevel.client stop
uv run --frozen python -m lowlevel.client walk --forward 0.2 --seconds 5
uv run --frozen python -m lowlevel.client arm-walk --minutes 30
uv run --frozen python -m lowlevel.client level-imu
```

It exits 0 when done, 1 when refused (it prints the reason) and 2 when the daemon does not answer.

**Recovering from a stop.** What stopped the robot decides what to do; `status` and `stand` say which.

| What stopped it | What `status` and `stand` say | What to do |
|---|---|---|
| The model's `stop` | Fault `stop requested`, motor power on | `stand` |
| The IMU bridge went silent | Fault `IMU bridge silent`; `stand` names the bridge | Replug its USB (or fix the flash or udev rule), then `stand` |
| Cutoff 1: the dump resistor hot | Fault `dump resistor hot`, `status` shows `resistor_hot`, motor power off. `stand` and `power-clear` are refused while it stays hot. Once it cools, `stand` says the power board latched the stop | Let the resistor cool, and find why it dumped so long (a stuck clamp, or a run of hard braking on packs). If it keeps heating with motor power off, the dump itself has not stopped, which no stop cuts: once the robot is down or in the hoist, pull the key, the only thing short of the dump fuse that ends it. Then `sysid.bench power-clear --channel can4` and `stand` |
| E-stop, RC stop, or cutoff 2 on a hot dump resistor | Motor power off: `stand` says the power board latched the stop, and names any CAN bus fault as following from the cut | Fix the cause, release the e-stop, switch the transmitter on and to run, then `sysid.bench power-clear --channel can4`. If it reports motor power on, `stand`. If still off: stop the daemon, shut the mini PC down, pull the XT90-S key for 5 s, put it back (if C1 found the RC relay boot-protected, toggle channel 5 STOP then RUN so COM-NO closes), start the daemon, `stand` |
| An actuator reports a fault after a cut | `stand` names the joint and its fault | Record the fault bits, then restart the daemon |

A gripper holding something keeps its squeeze through every stop, and nothing opens it while the robot is stopped: `stand`, then `release`; if it cannot stand, stop the daemon and pull the key, which cuts the servos' 12 V rail and lets the jaws go (check 2026-12-02, CRC-4). `stand` may first answer that it is waking the actuators after a power cut: call it again. `power-clear` reads both
stops before it sends anything, through the daemon's `status` while the daemon runs and from the IMU bridge otherwise,
and refuses with nothing sent while either still reads as a stop or the dump resistor reads hot. Before C6 fits the bridge, check both by eye, add
`--no-bridge` and type `released` when it asks. Pulling the key also cuts the mini PC, so stop the daemon first to
keep its logs; never pull it after a model's `stop`, which needs only `stand`. If C1 shows `power-clear` never works,
move the PC's converter ahead of the key (the last row of `docs/plan.md`'s "What only hardware can prove"). A `wiring_fault` in
`status` is different: fix the stop wiring, then restart the daemon.

**Ending a session.** In this order, every time:

1. Bring the robot to rest: on the stand, `stop`, and the arms sink under damping; on legs, take its weight on the
   hoist first.
2. Stop the daemon: `sudo systemctl stop tk1-daemon`. It damps every joint for 2 s, resets the actuators and saves
   its log.
3. Shut the mini PC down: `sudo shutdown now`, and wait for its power light to go out. The PC runs from the power
   board, so the key cuts it: pulled first, it loses the logs still in memory and can leave the disk needing a
   check.
4. Pull the XT90-S key. Tethered, switch the supply off at the wall as well.
5. On packs, meter both and write the voltages beside the session's log. If the robot will stand for more than a
   day, take them out and storage-charge them (section 11).

A low-battery stop and a pack alarm end the session the same way, from step 2: daemon, PC, key.

## 9. Gates

Spend on the next order only after the gate before it passes.

- **Bench gate (C1 to C4):** only what order-1 hardware runs, with no daemon. C1's boot latch, status bit, clamp
  and fuse tests recorded, and the timer relay's mode and delay proved; `sysid.fit` prints PASS or PASS WITH NOTE for the RS02 and
  for the RS03 (residual under 40% of the log's RMS torque with every note written in the build log, and the RS03's parameters inside the trained ranges); neither overheats at its stall torque, held to a settled
  temperature (RS02 6 N·m, RS03 13 N·m); the regen clamp holds through C4's drop and catch; C4a's proof-load is on
  record for the RS03; C3's angle check passes on the RS02, RS00 and EL05, powered and unpowered; C3b's
  30-minute bridge log passes; the power board's and the hub's hole patterns and the board's revision are measured
  against `cad/torso.py` (section 2's arrival check), so T04 is cut to the boards that came; and the first RS02's
  output thread depth is on record (C3), so the arm screws are the right length. An RS03 that fails its fit or its hold is a retrain decision made now, not a reason
  to wait. Checks that need the daemon (the can4 unplug, the trunk pull, the model's stop) are in C6 and C7. Then
  place order 2.
- **Top-half gate (C5 to C7):** on the stand, a model driving it over MCP picks and places on command 7 times in
  10, and the e-stop and RC stop both damp it at once and cut motor power about 0.3 s later, with `wiring_fault`
  null. Order 4 also waits on what was bought early to de-risk it: C4 and C4a recorded for the RS03; C4b recorded
  for the RS03 on L03 and the RS06 on L08, each a pass or a written decision to retrain or add metal; the hub's
  full-traffic check (section 2) passed; the RS06's output thread depth (C3) on record and L06's ankle screws
  checked against it; and RobStride's answer on the bearing moment rating filed, or C4a's result
  standing in for it. Then place order 4.
- **Legs gate (C9):** the phone's tracked displacement (`skills.check phone-track`) matches a tape measure within 2 cm
  over 0.5 m, the robot walks
  5 m ten times in a row in the hoist with the rope slack, then "bring me the bottle" from 3 m succeeds 7 times in
  10. Between laps it stands, and for how long is not a number to remember: stand until `status` allows walking.
  After every lap read `overload` in `status`, each leg joint's share of its overload allowance. A new walk starts
  only with every joint at 0.5 or less. Above that `walk` refuses and says how many seconds to stand: stand that
  long and call it again. Never answer a refusal with `stop`: on legs a damped robot falls into the hoist. The
  supervisor damps the robot by itself at 0.8, and the 0.5 is what keeps a whole lap away from that. In
  simulation the policy asks for no rest. At 21.79 kg the right ankle pitch runs at 3.5 N·m RMS against the RS06's
  8 N·m standstill rating, and `python -m tools.walk_eval --long` runs the clock rules this guide used to give
  through the real supervisor: a continuous walk of 600 s ends without a trip, and so do 60 s of walking with 30 s
  of standing and the laps with 30 s rests, none above 0.00 of any joint's allowance. The same command then walks
  this gate, the laps and the bottle tries, standing whenever `walk` refuses, and must end without a trip; 1 s
  rests, the thermal model's own figure, hold the tally flat. It walks each try back with 0.5 kg in the hand and
  that arm in the carry pose, the left hand and the right in turn. The bottle tries follow the same rule: `walk_to`'s
  2 m calls meet the same refusal. The simulated drives heat by the vendor's curve, not as the real ones do on the
  legs' small plates: until C4b says what the real drive tolerates, that is the whole rule: no walk starts above
  0.5, whatever the clock says.
- **Wheels gate (C8), only if the optional wheeled base is built:** drives to a table 3 m away and picks up the
  bottle, 7 times in 10.

## 10. Workshop hoist

A rolling frame of 2x4s and a 2x6 from a home centre, built before the top half arrives. The robot hangs from it by
its two M8 eye nuts (DIN 582, on T02) on a spreader bar, chains, a rope over a pulley and a cleat: raised with its feet clear while it is
built and zeroed, and lowered with 50 mm of slack while it learns to walk. A plywood hanger plate bolts onto the
pelvis plate in the torso's place so the legs can hang from it too. Cut list, shopping list, steps, the drop test to
run before the robot ever hangs from it, and the clearance checks are in [fixtures.md](fixtures.md), generated by
`tools/fixtures.py`.

On legs the daemon refuses to walk until an operator, at the robot with it in the hoist, runs
`uv run --frozen python -m lowlevel.client arm-walk --minutes 30` and gives the sudo password: the arming is a file only
root can write, no RPC or MCP tool can arm, and any trip or stop ends it. `arm-walk --minutes 0` before the robot comes
off the hoist. Remove that gate only when the fall test in `docs/plan.md` passes (review 2026-12-01, TKS-5; check
2026-12-02, CRC-1, CRC-6).

A blocked or knocked arm (C7's check) damps every joint today, the legs included: on legs the robot loses its stand
hold and sags into the hoist, where in simulation it is past 100 degrees a second after the trip. The owner chooses
before C9 whether an arm trip keeps damping everything, damps only that arm, or damps the arm and holds the legs
(check 2026-12-02, CRC-2).

## 11. Battery rules

- Two 6S packs in series: 50.4 V full, 44.4 V nominal. The robot refuses to stand below 43.2 V and drops
  to damping below 40.8 V, and `status` says to pull the key from that moment. Sixty seconds after that trip the daemon
  switches motor power off at the power board, unless it has read 43.2 V or more since: a pack that rebounds above
  40.8 V once the load is gone is still flat. End the session then, in section 8's order (daemon, PC, key): the computer, cameras and servo converter
  still draw about 30 W, and the board's own cutoff is 20 V (1.67 V per cell), so a pack left in drains towards
  damage in 10 to 30 minutes. Charge both packs before the next run: until the pack reads 43.2 V or more, `stand`
  names the cut, `power-clear` is refused, and motor power switched back on any other way is cut again within seconds.
- On arrival, inside the seller's return window and before C7 fits them: on the charger, record each pack's cell
  voltages and internal resistance in `logs/power/packs.csv`. Reject a pack that is puffed or dented, has a cell
  outside 3.7 to 3.9 V, cells more than 0.03 V apart, or a cell 1 mohm above the pack's lowest. Measure each pack
  too: one larger than `BATTERY`, 45 x 157 x 52 mm, goes into it and through `cad.check` and the strap test before it
  is fitted; over 47 mm thick it overhangs P04's floor. Balance-charge
  both, storage-charge them, and keep them as a pair: they charge, run and rest together.
- Before every fit, meter both packs: within 0.1 V of each other, or balance-charge both first. A stored pack in
  series with a full one reads 48 V and passes the stand check, and the weak pack can reach 2.8 V per cell before
  the 40.8 V trip. While the packs are in, a balance-lead alarm set to 3.3 V per cell sits on each. That is under
  the trip's 3.40 V per cell, so on a balanced pair the daemon's damped stop at 40.8 V always comes first, and an
  alarm means one pack is lower than the total shows. When one sounds, do not pull the key first: that drops the
  actuators limp with no damping and cuts the PC with the daemon running. Call `stop`, lower the arms or let the
  hoist take the robot, stop the daemon, shut the mini PC down, then pull the key. C7b checks that a run down to the 40.8 V stop on
  balanced packs ends with no alarm.
- The pack fuse is a Littelfuse JLLN050 Class T in an LFT300601C block, fitted in the fuse lead in place of the
  order-1 MAXI before the packs go in. Twelve cells at 1.5 to 3 mohm (one buyer measured 1.5 to 2.3 mohm on a
  Turnigy 5000 mAh 6S 40C) plus about 5 mohm of leads give 50.4 V / 0.023 ohm = 2.2 kA, down to 1.2 kA. The MAXI
  breaks 1 kA at 58 V and a Blue Sea MRBF 2 kA; the JLLN050 breaks 20 kA at 160 V DC. Write the fault current
  from the measured resistances into `packs.csv`. The MAXI stays the bench fuse: the supply limits a fault to 18.75 A.
  The block sits ahead of the XT90-S key, so its pack-side lug is live, with nothing ahead of it but the pack,
  whenever a pack is in: its cover, LFT30060FBC, stays on, and the packs come out before the cover does, for any
  work on P04, the waist screws or the fuse.
- Every other fuse on the pack-fed bus is a 58 V MINI, which breaks 1 kA, as the MAXI does. The servo converter's
  5 A feed fuse (0997005.WXN) tees off the bus at the board, so a short past it draws the packs' fault current
  through it: 1.1 to 1.9 kA with the tee's 2 x 250 mm of 14 AWG, the fuse standards' prospective current, figured
  with the fuse replaced by a link. It opens long before the JLLN050 and may fail to break that arc, and nothing then
  promises to clear it: the arc takes most of the bus's 50 V, so the current left through it can sit under what the
  50 A Class T needs to open, with the MINI's 32 V holder burning on T04 above the packs. The MINI and MAXI holders are
  32 V parts used outside their listing on this bus (owner's decision 6, `bom/items.yaml`; Littelfuse's datasheet
  officially rates the suffix-M `0FHM0002ZXJM` MINI holder 58 V DC, 30 A, IP67, ready for owner approval to switch all
  three MINI holder lines). The dump fuse meets the packs only if the
  resistor's two leads short together, and then through the board's dump switch. The tether's 20 A fuse and the 12 V
  rail's 3 A fuses sit behind supplies that limit their own current. A servo feed fuse that breaks the packs'
  current is Littelfuse's KLKD005 (10 x 38 mm, officially rated 600 V DC, 50 kA DC interrupt per Littelfuse's datasheet) in a 10 x 38 mm holder, about 65 USD with a spare
  (`bom/items.yaml`, servo-feed): the owner's decision, made before the packs go in, which they do not do with the 5 A MINI there (Neon review 2026-12-02, C5; re-check tk1-hardware-1 F3).
- Charge each pack on its own channel, in the LiPo bag, on a non-flammable surface, attended.
- Store at 3.8 V per cell. Retire a pack that is puffed, dented, or was in a hard fall.
- Unplug the XT90-S key whenever nobody is next to the robot, except while it is tethered with no pack in it
  (section 12).

## 12. Tethered mode

For long sessions with the top half on its stand, run it from the bench kit's Mean Well LRS-600-48 through the tether
lead (order 1) instead of the packs. Legs and walking stay on the packs: a trailing cable can snag a walking robot,
so only the top half on the stand ever runs tethered.

- Pull both packs out first. The tether's XT90 plugs into the fuse lead where the packs' series lead goes, so the
  50 A fuse and the XT90-S key stay in the circuit. Never connect the supply and a pack at the same time: a charged
  pack sits at up to 50.4 V and would drive current back into the supply's output.
- Switch off: key out, supply off at the wall. Plug the tether in, switch the supply on, then put the key in (if C1 found the RC relay boot-protected, toggle channel 5 STOP then RUN after key-in so COM-NO closes). Strap
  the lead to the stand column so a tug pulls on the stand, not on the connector.
- Leave the supply at its factory 48.0 V, with its input switch on 115 V. The power board stops a regen dump only
  once the bus is back under the clamp setting plus 2 V, so a supply turned up past 50 V would keep a started dump
  running into the resistor. If it ever has to be trimmed, do it only through the hole in the cover X13, with the
  insulated trimmer screwdriver, on 100 to 120 V at the inlet (section 5).
- The power board's regen clamp is what protects the supply when an arm brakes. The supply cannot take current
  back, and its overvoltage trip sits anywhere from 55.2 to 64.8 V (Mean Well's datasheet, 2025-09-12). It latches:
  it stays off until it has been off at the wall for about 4 minutes and is switched on again (datasheet, note 9).
  Set for 48 V, the clamp dumps from 54 V, under that trip. C1 sets it so on this supply, and C4 proves it by
  dropping and catching a loaded bar.
- **Tell the robot it is tethered.** Set `power_source: bench` in `config/robot.yaml` before starting the daemon. It
  then writes the 48.0 V setting, so the board dumps from 54 V, under the supply's lowest trip. It reads the input
  first. Above 49 V a pack must be fitted, and a full pack would hold the bus above the dump's 50 V stop point, so the
  resistor would dump until the pack is flat. With no reading it cannot check. In both cases it writes the pack
  setting and refuses to start. Set it back to `pack` before the packs go back in. If that is forgotten, a charged
  pack makes the daemon refuse, and a pack under 49 V runs safely on either setting.
- **Pull the key for 5 s after a power-board setting changes.** The power board's newer manual (V1.5) says parameter
  writes act only after a power cycle, and the daemon writes both `0x8003` (regen clamp) and `0x8001` (branch
  overcurrent trip) at every start. Keep this rule whenever either `CLAMP_NEEDS_KEY_CYCLE` or `TRIP_NEEDS_KEY_CYCLE`
  is `True` (delete it only once C1 and `0x8001` act-timing proof allow setting both to `False`):
  - **Clamp (`0x8003`, while `CLAMP_NEEDS_KEY_CYCLE` is `True`):** on every change between `pack` (50.4 V) and `bench`
    (48.0 V). Without that the first tethered session clamps from 56.4 V, above the supply's lowest trip, and the first
    pack session after a tether clamps from 54 V with a full pack resting at 50.4 V, above the 50 V stop point, so a
    dump that started would not end.
  - **Branch overcurrent trip (`0x8001`, while `TRIP_NEEDS_KEY_CYCLE` is `True`):** on first boot from the factory 80 A
    default, and on every `lower:` change between `stand` (20 A) and `legs` or `wheels` (40 A) (section 6, C8, C9).
    Without that a `stand`-to-`legs` swap leaves 20 A active across 22 actuators (risking a mid-stride branch cut with
    no damping) and a `legs`-to-`stand` swap leaves 40 A active on the top half.
  - **Procedure:** always perform this key cycle unconditionally on every `power_source` or `lower:` change while the
    corresponding flag is `True`: start the daemon (it writes the new setting and persists a pending record in
    `/var/lib/tk1/key-cycle-owed` before sending the setup frames, so failed starts, daemon restarts, and
    `sysid.bench power-setup` writes cannot lose it), stop it, shut the mini PC down, pull the XT90-S key for 5 s, put it
    back (toggle channel 5 STOP then RUN if C1 found the RC relay boot-protected), run
    `sysid.bench power-key-cycled --channel can4` (which verifies the host rebooted — Linux boot ID changed since the
    write — re-reads `0x8003` and `0x8001`, refuses if either disagrees with the written value, and clears the pending
    record; on the Order-1 wall-powered bench PC in section 7/C1, or if the mini PC is powered ahead of the key per
    section 8 so it does not reboot, start `sysid.bench power-key-cycled --channel can4 --wait-cycle` first and pull
    the key for 5 s while it witnesses >= 5 s of power-board CAN silence), and start the daemon again. During
    `--wait-cycle`, pull only the XT90-S key — never the CAN lead or USB-CAN hub — since a >= 5 s CAN unplug looks
    identical to silence without a board-side restart signature (C1 checks whether any board-side volatile register,
    such as `auto_report` or `0x6004`, resets on power cycle so `--wait-cycle` can require it if available). If
    `/var/lib/tk1/key-cycle-owed` is ever corrupted on disk, the daemon fails closed and `power-setup` refuses to
    overwrite it: on a wall-powered PC, recover by running
    `sysid.bench power-key-cycled --channel can4 --wait-cycle --reset-corrupt` and pulling the XT90-S key for 5 s while
    it witnesses CAN silence and verifies `0x8003`/`0x8001` readbacks; on the 24 V-powered robot, run
    `sysid.bench power-key-cycled --channel can4 --reset-corrupt` to replace the corrupt regular file with a clean
    boot-ID-stamped pending record, then shut the mini PC down, pull the XT90-S key for 5 s, reboot, and run
    `sysid.bench power-key-cycled --channel can4` (then run `power-setup` or start the daemon to verify settings). On a volatile `0x8001` board (where
    `0x8001` reverts to `80 A` at power-off), `power-key-cycled` refuses when `0x8001` reads back `80 A` while
    `TRIP_NEEDS_KEY_CYCLE` is `True`, and the daemon keeps refusing `stand`, `walk`, and `set_arms` until C1 Step 4's
    >10 A branch-load test proves `0x8001` acts immediately and `TRIP_NEEDS_KEY_CYCLE = False` is set in
    `lowlevel/powerboard.py` — after which `sysid.bench power-key-cycled --channel can4` clears the pending record (add
    `--wait-cycle` and pull the key for 5 s on the wall-powered bench PC if `CLAMP_NEEDS_KEY_CYCLE` is still `True`,
    outcome (c)) and `sysid.bench power-setup --channel can4 --source bench` (without pulling the key) restores `20 A`
    live (or start the daemon, which writes the body's trip on start). The daemon reads both settings before writing them: when either
    differs from what it writes (and its flag is `True`) — or whenever an unacknowledged record remains in
    `/var/lib/tk1/key-cycle-owed` — it prints a warning as soon as hardware opens, damps if running, refuses `stand`,
    `walk`, and `set_arms` with that reason, and `status` shows it under `power_board.key_cycle_owed`. A `null` reading
    in `status` means no write is pending in the record (not hardware proof that a key cycle occurred).
    `sysid.bench power-read-clamp --channel can4` reads `0x8003`, `0x6004`, and `0x8001` without writing them.
    If the board fails to answer a pre-write read-back before startup setup or within 1 s after a mid-run re-setup,
    the daemon prints a startup warning when startup read-back is lost and `status` shows an advisory
    `power_board.readback_lost` warning because the daemon could not tell whether the setting changed (and
    `sysid.bench power-setup`, `power-clamp-test`, and `power-overcurrent-test` print a `WARNING:` line): check the
    live registers with `sysid.bench power-read-clamp --channel can4`, pull the XT90-S key for 5 s if a setting may
    have changed (shutting the PC down first on the robot), and restart `tk1-daemon` (or `tk1-daemon-harness`) to
    clear the in-memory warning.
- The e-stop and the RC stop act on the power board, so they cut the actuator branches exactly as they do on the
  packs. Keep both within reach whenever it moves.
- The robot reads the supply as its pack. A steady 48 V clears the 43.2 V stand threshold and the 40.8 V damping
  threshold in `lowlevel/safety.py`, and no other code estimates charge. The supply gives 12.5 A, 600 W. Asked for
  more, it limits current and the voltage falls, so the robot drops to damping below 40.8 V; after 3 s of overload
  the supply shuts down and latches as it does on overvoltage. Nobody has measured the top half's draw yet: C7 logs
  it.
- With no pack in the robot, the rule to pull the XT90-S key whenever nobody is next to it does not apply. The
  e-stop and the RC stop still go with it: within reach, the transmitter on, whenever it moves.
