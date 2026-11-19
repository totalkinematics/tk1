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

Four orders, each placed only after the previous phase passes its gate (section 9). The top half comes first, so
the robot works on its stand long before it walks. Prices, links and which prices are estimates are in
`docs/bom.md`.

| Order | When | What | Cost |
|---|---|---|---|
| 1 | Now | Bench kit: one RS02, one RS00 and one EL05 (each goes into an arm afterwards; C3 checks all three models before order 2), the legs' spare RS03 (C4 tests it before order 4), CAN hub, power board, the dump resistor and its 3 A fuse, bench supply and the tether lead that later runs the top half from it, the XT90-S key and 50 A fuse lead (the bench main switch), a 2NC e-stop in a 22 mm box, RC radio and relay, wiring, bench fixtures and their screws, the proof-load lever X14, tools, meters, hand tools and consumables. The IMU and its two ESP32-C3 bridge boards, proved on the bench before the torso parts are cut. A travel router for the robot's network. The mini PC: the bench tools need Linux for SocketCAN, and it moves into the torso later. The stand: plates S01 and S02, column, brackets and feet, so it is ready before the torso parts arrive | about $2,690 |
| 2 | Bench gate passed | The top half: torso parts, batteries, the other arm actuators, arm and head parts with the phone frame, cameras, servos, grippers, the workshop hoist, the RS00 bench adapter. One of the legs' two RS06 with its bench adapter (ring X07, spacer X10) and one more L03 and L08 plate, so C4b measures both leg models' heat on their own plates before order 4 | about $3,290 |
| 3 | Not planned: optional, any time after the top-half gate | The wheeled base: chassis, two RS00, wheels, tyres, casters | about $700 |
| 4 | Top-half gate passed | The legs: 11 actuators (their spare RS03 came in order 1 and one RS06 in order 2), leg parts, pelvis plate, bearings | about $3,110 |

The planned build, without the wheeled base, is $9,090 at sellers' prices. With the optional wheeled base, $9,791.

Those are sellers' prices. What lands at the door is more, and `tools.bom` prints it: each order with import duty by
seller, one shipping charge for each cart, and 7% sales tax. **The planned build lands at about $10,183 before tax,
$10,896 with tax, and $12,530 with 15% contingency on top: that last figure is the cash to set aside.** The table is
at the top of `docs/bom.md`. Order 1 alone lands at about $2,948, $3,155 with tax.

How far to trust it: the duty rates, the shipping charges and the tax rate are stated estimates in the `landed` block
of `bom/items.yaml`, none read at a checkout. China-shipped goods pay about 41.5% (actuators, electronics) to 77.5%
(machined aluminium, steel), the sourcing study's rates of 18 November, since de minimis no longer applies to China;
Amazon, US-warehouse and duty-paid sellers carry no duty. About $4,000 of the sellers' prices are themselves
estimates, and custom-part prices are good to about 40% until the files are quoted: that alone can use $500 of the
contingency. The round-3 review, working from the sourcing study's own dearer prices for fasteners, wiring and custom
parts, put the cash needed at $13,500 to $13,800. Treat $12,530 as the low end of the range and that as the high end
until order 1's real carts say which. Reaming the H7 holes ourselves (section 3) is already in these prices; it
saves about $700 over the vendors that quote H7.

Buy every RobStride actuator from RobStride's own Amazon store (RobstrideDynamics): shipped by Amazon, duty paid,
2 to 5 days, up to 30 per order. Before order 4, check that six RS03s can ship at once. Email RobStride now, before
order 2 buys the other seven arm actuators: ask for the output-bearing moment rating of all five models (RS03, RS06,
RS02, RS00, EL05), the EL05's torque scale (its manual says 6 N·m in the frame text and 5.5 in the sample code), and
a quote on the leg actuators. A quote beats Amazon only below about $160 per RS03 and $105 per RS02, so the email is
mostly for the ratings. C4a's proof-load is the bench's own answer for the RS03 if the reply never comes.

### Placing order 1

Order 1 is 18 carts with lead times from the same day to 6 weeks, and Amazon's 30-day return window starts when a
part arrives. `docs/bom.md` lists every cart with its lines under "Order 1 carts", generated from `bom/items.yaml`;
the table below is the same sellers in the sequence to place them, so the bench actuators arrive after the parts
that power and talk to them. Nothing in order 1 is optional for C1 to C4 except what the lines say to skip if owned.

| When | Seller | What | Why then |
|---|---|---|---|
| Day 0, first | DigiKey | The e-stop: the IDEC from whichever seller a browser shows in stock, else the Schneider XB5AS8444. In the same cart the dump resistor (Ohmite HS100 10R J) and the 58 V MAXI and MINI fuses | DigiKey showed no e-stop in stock and 6 weeks. The power board will not power on without the resistor, so C1 waits on this cart |
| Day 0 | RCDrone | The power board and the CAN hub. Ask in the order notes whether the board ships with the mating leads for its 5 V, 24 V and CAN LINK ports | 10 to 25 days from Shenzhen, the slowest cart |
| Day 0 | Flyingtech | The RC relay | From the UK, 1 to 2 weeks; C1 stage 3 waits on it |
| Day 0 | ATC Semitec | The ST-22 thermal cutoffs, a pack of ten | From the UK, about a week |
| Day 0 | Mouser, and the line `docs/bom.md` gives to Mouser and Amazon | Ten 3 A dump fuses and their Littelfuse 0FHM0002ZXJ MINI holder, and a second holder for the tether if Amazon's is not that part; the mains kit: the Schurter inlet from Mouser, its cord, wire, terminals and gland from Amazon | 2 to 4 days |
| Day 0 | Jameco | The bench supply | About a week |
| Day 0 | SendCutSend | X01, X09, X14, S01, S02, with the settings in section 3 | About a week, plus 1 to 2 days each for countersinking, tapping and hardware |
| Day 0 | Misumi | The column, by the part number `docs/bom.md` prints (HFS8-4040, S01's cut length in mm, HPW), and the four corner brackets | Before paying, check that the configurator shows HPW as M8 depth 15 with a helical insert: the screws are sized for it, and a cut length is not returnable |
| Day 0 | McMaster-Carr | One pack of each fastener size with a count in `fasteners.csv`'s `order_1` column | 1 to 2 days |
| Day 0 | Amazon | The mini PC, the wiring kit, the tether, the XT90-S key and fuse lead, two stop delay relays (FRM01, 5 V), the e-stop box, the ESP32 boards, the bridge bench hookup, the stand feet, the meters, the consumables and the hand tools | 2 to 5 days. Nothing waits on them, and the PC's checks fill the wait |
| Day 0 | Walmart, Adafruit, GL.iNet | The radio and receiver; the IMU; the router | 2 to 7 days |
| Day 0 | any tool seller | The tools line, less what the makerspace has | The reamers and the countersink bit are needed when the plates land |
| Day 0 | hardware store | The lever bar and weights, the hold-down board, hooks and foam block | Same day |
| Day 0 | makerspace | The prints: X02, X03, X11, X13 | A few evenings; X02 in PA6-CF |
| When RCDrone's tracking shows the hub in the country, or on day 0 | Amazon (RobstrideDynamics) | The RS02, RS00, EL05 and the spare RS03 | 2 to 5 days; their 30-day windows then cover C1, C3 and C4. Read the return date printed on each listing first: Amazon's holiday rule has made purchases from 1 November to 31 December returnable until 31 January (a secondary report of its October 2026 notice, not read on Amazon). If the listing says 31 January, order all four on day 0: the one stock-out seen so far was at this seller |

Arrival checks, inside each seller's return window:

- Mini PC, within Amazon's 30 days: Ubuntu 24.04 and `docs/software.md`; it joins the router by Wi-Fi; set the BIOS to
  power on when power returns and check it over ten cycles of its adapter. Then the timing check, run the way the
  service runs. A login shell may not ask for real-time priority (Ubuntu's `RLIMIT_RTPRIO` is 0), so the daemon is
  started under the service unit's own scheduling, with every property copied from `config/tk1-daemon.service`:

  ```sh
  sudo systemd-run --pty --collect -p User=robot -p WorkingDirectory=/home/robot/robot -p Nice=-10 -p LimitRTPRIO=50 /home/robot/.local/bin/uv run python -m lowlevel.daemon --sim --body legs --realtime
  ```

  In a second shell, load it as the robot will: `stress-ng --cpu 3 --taskset 0-2`, then
  `uv run python -m lowlevel.client stand`, `uv run python -m lowlevel.client walk --forward 0.2 --seconds 600`, and
  in a third shell `uv run python -m lowlevel.client status --watch --interval 0.02 --keys scheduling,tick_gap_p999_ms,tick_gaps_over_6ms,tick_gaps_over_20ms,pace_resyncs`
  as the skill-rate poller. Read the counters as their change over the 10 minutes of walking, not since start. Pass:
  `scheduling.error` null, `tick_gaps_over_6ms`, `tick_gaps_over_20ms` and `pace_resyncs` unchanged from the walk's
  start to its end, `tick_gap_p999_ms` under 5 (`tick_gap_max_ms` is the largest since start, so one start-up
  outlier would fail it for the whole run), `ps -eLo tid,cls,rtprio,psr,comm` shows only the control thread as FF,
  on core 3, and `cat /sys/class/thermal/thermal_zone*/temp` stays under 85000 (85 C) at the end. It
  is a `--sim` run: `loop_overruns` and `loop_overloaded` read simulated time there and prove nothing, so they are
  not in the pass line. Not yet run on Linux; the first run on the N100 is the proof of the command itself.
- CAN hub, the week it lands, before any actuator: jumper can0 to can1 and can2 to can3 (H to H, L to L, all four
  120 ohm DIP switches on). Run `cangen can0 -e -L 8 -g 0.33` and the same on can1, can2 and can3 for 10 minutes,
  with `candump -t d any > logs/bench/hub.log` and `ip -s link` before and after. That is 12,000 frames a second
  through the hub, a full robot's traffic; one bench actuator is 500. Pass: no ENOBUFS from `cangen`, no RX drops,
  no bus-off, no gap over 2 ms in the log. Unplug and replug the hub three times and note with
  `udevadm info /sys/class/net/can0` whether can0 to can4 keep their ports; if not, pin them with a udev rule before
  C1. Record the figures beside C1. The same check is a condition of order 4 (section 9).
- Power board and hub: C1's board-alone stage the week they land.
- Actuators: C3 the week they arrive, C4 on the RS02 and the RS03 before day 30. The RS03 is the legs' own model,
  bought early so that its fit, its hold and C4a's proof-load are on record before order 4 is paid for; left in its
  box it proves nothing and its return window closes.

## 3. Getting the custom parts made

| Process | Vendor | Upload | Settings |
|---|---|---|---|
| CNC | JLCCNC | `cad/out/step/<ID>_L.step` and `_R.step` | 6061-T6, bead blasted, no anodizing. Paste the part notes from `parts.csv` into the order notes: threads, H7 bores |
| Laser | SendCutSend | `cad/out/dxf/<ID>_L.dxf` and `_R.dxf` | 6061-T6 or 5052-H32 at the thickness in `parts.csv`. Add their tapping service on the holes the notes name, their countersinking where the table below says so, and their hardware insertion for the PEM S-M4-0 clinch nuts in S01 and W02 (four each, from below, as the notes say) |
| Laser, 0.160 and 0.190 in | Xometry | `cad/out/dxf/<ID>_L.dxf` and `_R.dxf` | L03, L04, L08, L09, P02 (0.160 in) and T03 (0.190 in), 6061-T6. SendCutSend and OSH Cut stock 6061-T6 at 0.125 and 0.187 in and nothing between. `tools.bom` sends each cut part to the first vendor that stocks its material at its thickness |
| Sheet | SendCutSend | `cad/out/dxf/<ID>.dxf` | Bending service, 5052-H32. The flat patterns use SendCutSend's own bend radius and K-factor for each thickness, from their bending calculator. Bend lines are on layer BEND, all bends 90 degrees. Upload the DXF, not the STEP: the folded models have sharp corners, which their app rejects |
| MJF | JLC3DP | `cad/out/step/H01.step`, `H02.step` | MJF PA12, natural grey |
| Print | makerspace | `cad/out/step/X02.step`, `X03`, `X06`, `X10`, `X11`, `X13`, SO-101 gripper files | PETG or PA6-CF, 5 walls, 40% gyroid. Dry nylon first. X02 carries C4's full stall torque, so print it in PA6-CF; with no PA6-CF printer, order X02 from JLC3DP in MJF PA12 like H01 |

The DXFs cut every countersunk hole as its plain clearance hole. The `countersinks` column of `parts.csv` lists each
part's countersinks, read from its STEP: count, screw, cone diameter, depth, and the face as the DXF shows it,
looking down at it. The 90 degree countersink bit set in the tools line goes to 19 mm.

| Parts | Countersinks cut by | Why |
|---|---|---|
| X01, X07, X08, X09, A05 | SendCutSend's countersinking service | 0.125 in or thicker and at most 60% of the thickness deep, their limits |
| L03, L04, L08, L09, P02 | Xometry, if the quote offers it from the STEP; otherwise by hand | Xometry's laser pages do not mention countersinking |
| T01 | SendCutSend's countersinking service, on the outer face before bending | 0.125 in sheet, the M3 cones 1.75 mm deep, 55% of the thickness: inside their limits. The heads seat in T01 with T03 behind it |
| S01, S02 | By hand | The M8 cones are 4.45 mm deep in 6.35 mm plate, 70%, over SendCutSend's 60% limit. Cut them on the makerspace's drill press with the 19 mm bit; a hand drill wanders on a cone this size |
| CNC parts | The machine shop, from the STEP | JLCCNC machines them with the part |

Three things to settle in SendCutSend's app before paying for order 1 (their pages, read 2026-11-19):

- Tapping. Their tapping page asks for an M4 hole drawn at 0.134 in (3.41 mm); the DXFs cut M4 tap holes at 3.3 mm.
  If the app will not put an M4 tap on X09's eight holes, order X09 untapped and tap them by hand with the M4 tap in
  the tools line, ten minutes' work.
- M8 countersinks. Their chart lists an M8 90 degree cone, 16 mm across and 3.94 mm deep. That leaves an M8 flat
  head's rim up to 0.95 mm proud: harmless under S02, which stands on 30 mm feet, and not acceptable on S01's top
  face, the waist. Try the four on S02 in the app (3.94 mm is 62% of the plate, over their 60% rule, so the app
  decides). S01's four stay on the drill press whatever it says.
- Time. Countersinking, tapping and hardware insertion each add 1 to 2 days: S01 takes hardware, X01 and X09
  countersinks, X09 taps. "About a week" is the best case.

Parts marked "left and right mirror pair" need both files. They are mirror images, not copies.

When they arrive, check before assembly:

1. Hold each part over its drawing in `cad/out/drawings` and count holes.
2. Ream every H7 hole to size. No vendor here holds H7: JLCCNC's best is +-0.02 mm, and a laser holds about
   +-0.13 mm. So the order notes in `parts.csv` ask for each H7 hole 0.2 mm small, and you ream it with the tool
   kit's reamers: the 19 H7 bores in L02, L07 and the foot (L14, after bending, which distorts it), and the 4 H7
   zero-pin holes in L01 (blind, 4 deep: the chucking reamer reaches within half a millimetre of the bottom, which is
   enough for a locating pin) and P02. This keeps L01, L02 and L07 at JLCCNC, about $700 under the only vendors
   quoting H7 (Xometry for L01, PCBWay for L02 and L07).
3. Every reamed H7 hole accepts its bearing or dowel with thumb pressure, no wobble.
4. Weigh every part and write the mass into `tools/mass_table.csv` (`weighed_g` column). `cad.export` keeps what you write there.

## 4. Hardware standards

- Buying: `fasteners.csv` gives each fastener's count for each order (`order_1` to `order_4`). Buy each order's
  counts plus 10%, at least two spares of each.
- Screws: 12.9 socket heads and 10.9 flat heads, M3 and M4, the lengths in `fasteners.csv`. The CAD picks
  each length so it engages at least one diameter and stops 0.6 mm short of the bottom of the actuator's thread.
  A screw that bottoms out before it clamps means the wrong length came out of the bag.
- Torque: M3 into actuator housings 1.2 N·m, M4 into actuator housings or RS outputs 2.8 N·m, M4 into an EL05
  output 1.0 N·m, M6 idler axles 4 N·m. The EL05's output thread is only 3 mm deep, so A03 and A07 are sized for
  the screws to engage 2.4 mm, and 2.8 N·m would strip it. Use a torque screwdriver. Loctite 243 on every screw into
  metal, then a line of paint pen across the head and the part, so a screw that backs off shows.
- Dowels: ISO 2338 m6, pressed into the actuator's output holes first, then the part slides over them by hand.
  The parts' dowel holes are called out F7 in their order notes (`parts.csv`), a slip fit over an m6 dowel. A part
  that has to be pressed onto its dowels has holes out of tolerance: stop and measure them rather than force it
  against the output bearing.
  Lengths come from the geometry. Never substitute a longer one: it bottoms out and the part will not seat.
- Every actuator housing bolts to aluminum. No plastic is clamped against an actuator anywhere.

## 5. Bench fixture (order 1)

X01 is a 6.35 mm 6061 plate that stands in two printed feet (X03) on four M5 x 70 bolts. The RS03 bolts straight
to it. X02 bolts to the output and clamps a 25 x 6 mm flat bar; weights hung on the bar load the actuator with a
known torque (torque = mass x 9.81 x distance from the axis).

The RS02, RS06 and RS00 do not fit X01 directly: the RS02's M3 circle (73 mm) runs 1 mm outside X01's 71 mm bore,
so its holes would be open notches. Screw each to its adapter ring first (X09 for the RS02, X07 for the RS06, X08
for the RS00), then bolt the ring to the back of X01 with the same eight M4 flat heads that hold an RS03. On the
RS02, X02 sits on the printed spacer X11; on the RS06, on the spacer X10; on the RS00, X02 bolts to the converter
X12. The bench kit's RS02 goes into a shoulder afterwards. Either way X02 meets the output where it meets
the RS03's, so the bar and weights are unchanged. The screws are listed in `cad/out/fasteners.csv`.

### Bench supply mains side (order 1)

The Mean Well LRS-600-48's terminals are open screws: 1 AC/L, 2 AC/N, 3 FG (earth), 4 to 6 -V, 7 to 9 +V. It never
runs uncovered. Wire it with the parts of the mains kit, cord unplugged:

1. Crimp 4.8 mm receptacles on 16 AWG wire and fork terminals on the other ends: brown from the Schurter DD11 inlet's
   switched line tab to pin 1, blue from its neutral tab to pin 2, green-yellow from its earth tab to pin 3. A T 10 A
   5 x 20 mm fuse in the drawer, rocker off. Set the supply's input switch to 115 V.
2. Pass the tether's two leads through the PG9 gland in the printed cover X13: red to +V (pins 7 to 9), black to -V
   (pins 4 to 6). Tighten the gland on the leads so a tug on the tether does not reach the terminals.
3. Slide X13 over the terminal end, fix it with the four M4 screws `cad/out/fasteners.csv` lists into the supply's side
   holes, and screw the inlet into its end wall with two M3 flat heads and nylocs.
4. Check by meter, cord unplugged: the cord's earth pin to the supply's case under 0.1 ohm, its line and neutral pins
   open to the case with the rocker on, and continuity line pin to pin 1 through the fuse. Then the tether polarity
   check (C1). Only then plug the cord in.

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
with the waist, and up through S02. The four rubber feet pass through S02 and take M6 nyloc nuts on washers. S01's top face is the waist: its four clinch nuts take the torso's tabs.
Stand it beside a table 0.5 to 0.6 m high, a coffee table or a child's table, with S01's front edge about 15 cm
from the table's edge.

### Torso (P04, T01 to T06) on the stand

![Torso](img/torso.png)

1. Hang the IMU bridge under the battery tray P04 on its two M3 standoffs, components facing down, its X along the
   robot's forward direction. `config/robot.yaml` already turns its readings right side up.
2. Stand the two side pans (T01) on S01 and fix their four tabs with the M4 tab screws `cad/out/fasteners.csv`
   lists for S01. Each lower module's top plate is a different thickness, so each has its own length; a screw from
   another module either misses the nut's thread or bottoms out. Before that, bolt the dump resistor (Arcol HS100) to
   the right pan's inner face over the four M3 holes above the compute tray, fins inward, on a thin even coat of
   thermal paste, with the screws `cad/out/fasteners.csv` lists for it. The pan is its heat sink.
3. Build the trays on the bench, then slide each in from the front and bolt it to the side pans:
   battery tray (packs strapped on edge, fuse), power tray (power board on nylon standoffs, CAN hub,
   12 V converter), compute tray (mini PC, USB hub, RC receiver and relay, servo adapter).
4. Bolt the shoulder doubler (T03) and RS02 shoulder pitch housing to each side pan from inside.
5. Fit the back panel T06 with its e-stop, XT90-S key socket and antenna grommet, then the top plate T02
   with the neck pan servo hanging under it. Fit the two lift points: an M8 hex head screw up from below on a
   washer, through the T01 top flange and T02, into a DIN 582 eye nut seated on T02. Turn each eye to face the
   other, then torque the screw from below with Loctite 243, holding the eye nut. The lengths are in
   `cad/out/fasteners.csv`.

### Arm (A01 to A11) and gripper, twice

![Arm](img/arm.png)

1. Print the SO-101 follower gripper body and moving jaw, and assemble them on their STS3215 as the
   SO-ARM100 instructions describe. Fit the wrist camera mount and camera.
2. Bolt the gripper's horn side to A07 (four M3, its holes sit 15 degrees off the six M4 holes on purpose),
   and A07 to the wrist roll EL05 output.
3. Hang the wrist roll EL05 under the forearm shelf (A05) on its 4 rear M3 screws.
4. The elbow RS00 bolts to A03. Press its 3 dowels into the RS00 output, slide A11 over them, then bolt the
   forearm through A11 to the output.
5. The arm yaw EL05 hangs under the A02 shelf on its rear screws. A03 bolts to its output.
6. Press 3 dowels into the shoulder roll RS02 output and slide A02 over them, its arm yaw EL05 already on the
   shelf, then bolt it down. The RS02 housing sits in the A01 ring.
7. Fit A01 to the shoulder pitch output first (flat heads, no dowels on this joint), then the roll housing.
8. **Zero.** The arms have no zero pins. At C7 the top half is on its stand; on legs it hangs in the hoist. Either
   way, with the arm hanging free, first set the digital angle gauge to zero on T01's vertical web (relative mode),
   so any tilt of the torso, on the stand or in the harness, drops out. Then read flat faces against it: shoulder pitch when A01's side plate reads zero,
   shoulder roll when A02's plate reads zero, elbow when the forearm (A05) reads zero, arm yaw when A03's
   side plate is parallel to the torso side pan (equal caliper readings front and back), wrist roll when
   the gripper's fixed jaw faces forward. Run `sysid.bench zero --channel <bus> --id <ID>` at each, then power-cycle.
9. Before first power, move every joint by hand through its range, one at a time and then the shoulder and elbow
   together. Nothing may pull a cable or touch. The gripper's servo lead and the wrist camera's USB lead follow the
   trunk tap by tap (`docs/harness.md`): each needs its own loop at every joint, and the servo plug has no latch.

### Head (H01, H02)

![Head](img/head.png)

The pan servo hangs under the top plate. The cradle H01 bolts to its horn and holds the tilt servo by its
sides. The head shell H02 is a yoke on the tilt servo's two horns, with the RealSense on the upper rib and
the stereo camera board on the lower one, its lenses at the two 16 mm holes.

The phone frame is printed on top of H02. Press two M3 heat-set inserts into its open end, on the robot's left,
and stick 0.5 mm felt on the lips. Slide the iPhone in screen forward, USB-C end first toward the open end, and close
it with H04, its slot over the USB-C port. The 1 m charging cable runs down the back of the neck to the 12 V to
USB-C PD module on the compute tray, with enough slack for full pan and tilt. The module takes its 12 V from the
24 V to 12 V converter's output, the mini PC's rail, through its own 3 A fuse, never from the servo converter:
20 W more on that 5 A rail would fold the servo bus when both grippers squeeze.

### Changing the lower module

Power off and pull the XT90-S key. Support the top module, unplug the two leg-trunk connectors under the battery
tray if a legged or wheeled module is fitted, take out the four tab screws, and lift the top module off. The front
two come out from the front. Reach the rear two from behind, through the open slot under the battery tray, with a
3 mm L-key, short leg down into the screw: on legs the hip yaw actuators block them from the front. Set the top
module on the other module's top plate and reverse. Nothing in the software changes: the daemon finds out which module is
fitted from which actuators answer. If nothing answers, it assumes the stand, so once a module is fitted for good,
set `lower:` in `config/robot.yaml`: the daemon then refuses to start with any other, which catches a loose trunk.

### Wheeled base (W01 to W07)

1. Bolt each RS00 to its mount W05 through the web, six M3 flat heads, output facing out. The output boss passes
   the web's bore.
2. Bolt the hub W06 to each output with its six M3 screws and three pins, then the wheel: inner flange W03, core
   W04, outer flange W07, four M4 screws into the hub. Roll the O-ring tyre into the groove.
3. Bolt both mounts to the chassis plate W01 with M5 screws. Fit the column and W02 as on the stand.
4. Screw the two ball casters under W01, front and back. Shim each so its ball sits 1 mm off the floor while the
   wheels stand on it: the wheels carry the robot, and a caster only takes weight as it leans.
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
   pitch, ankle roll), then run `sysid.bench zero --channel <bus> --id <ID>` for that actuator. Hip roll is zeroed with the printed
   gauge X06 standing on the yoke wall. `cad.check` proves every zero-pin path is open in the CAD.
   `zero` also switches the actuator to report positions in -pi to pi and saves both. The factory setting
   reports 0 to 2 pi, so a joint resting at -0.2 rad would read 6.1 and the robot would refuse to stand.
   Power-cycle afterwards and check that `status` shows every joint near zero.
8. Move every joint by hand through its range. Nothing may pull a cable or touch.

## 7. Wiring

![Wiring](img/wiring.svg)

- RobStride actuators have one connector set each and nothing passes through them, so each limb is a trunk
  with a tap at every actuator. Cut list, plugs and splices: `docs/harness.md`. The RS02, RS06, RS00 and EL05
  take an XT30(2+2). The RS03 takes an XT30 for power and a separate GH1.25 2-pin plug for CAN. The last tap
  of each limb carries a 120 ohm resistor across CAN H and L.
- Set the 120 ohm DIP switch on for every CAN hub channel and on the power board.
- Two stop paths. Software, fail-safe: the emergency stop's first NC contact, in series with a 100 C thermal
  cutoff strapped to the dump resistor's body, goes to the IMU bridge (GPIO 4 and GND). A press, a broken wire
  or a hot resistor opens the loop and the robot damps at once. Hardware, delayed and also fail-safe: an off-delay
  timer relay, powered from the power board's 5 V output and set to 0.3 s, stays energized while the robot may run.
  Its trigger is 5 V through the e-stop's second NC contact, a second 100 C cutoff on the resistor and the RC relay's
  COM and NC, in series. Its NC output goes to the board's e-stop terminal, which cuts motor power while closed. A
  press, an RC stop or a hot resistor drops the trigger, so the joints damp first and motor power is cut 0.3 s later. Losing the relay's 5 V, or a broken trigger
  wire, closes the NC at once and cuts. The daemon compares the two paths: if the stop reads pressed and motor power
  is still on 0.6 s later, `status` shows `wiring_fault` and `stand` is refused until the daemon restarts.
- The e-stop is an IDEC XW1E-BV402MFR, or the in-stock Schneider XB5AS8444: two NC contacts and no NO, push to
  stop, pull or turn to reset. On the bench, before C6 fits the IMU bridge, only its second NC is wired, with the
  second cutoff, in the timer relay's trigger loop; the first NC waits for the bridge.
- The dump resistor goes on the board's PRE/DIS_R terminals through a 3 A 58 V MINI fuse (Littelfuse 0997003.WXN)
  in an inline holder. The board's e-stop cuts only the branch outputs, not the dump, so the fuse is what ends a dump
  that will not stop: 48 V across 10 ohm is 4.8 A. A real dump lasts tens of milliseconds. The board will not power
  on with its pre-charge resistor open, so a blown fuse shows at the next key-in. C1 qualifies the value.
- The RC relay's COM and NO are not used. In the transmitter, set the
  receiver's failsafe for channel 5 to the stop position, so losing the transmitter closes the relay and
  cuts motor power in hardware. Channel 5's signal also goes to the IMU bridge (GPIO 5), and the robot counts
  as stopped unless that signal says run. So a transmitter that is off, unbound or out of range, or a
  receiver without power, also stops it, in software.
- Power the RC receiver and the USB hub from the power board's 5 V output, and the 24 to 12 V converter (for the
  computer, and through a 3 A fuse the phone's 20 W USB-C PD module) from its 24 V output: 56 W at 90% is 2.6 A of
  that output's 4 A. Leave the board's 12 V output empty: its regen dump works only while that output
  is on, its rating is 2 A, and two grippers closing at their 1.6 A limit would overload it, folding the output and
  turning the clamp off with no message (PWR-06).
- The servo bus has its own converter, a Mean Well DDR-60L-12 (18 to 75 V in, 12 V 5 A). Its input tees off the
  bus on the board side of the XT90-S key, on 14 AWG, through a 5 A 58 V MINI fuse (Littelfuse 0997005.WXN) in an
  inline holder at the tee. Its output goes only to the servo adapter's 12 V input. The key switches it with
  everything else. The e-stop and the RC stop cut only the actuator branches, not it, so software freezes the servos
  on a stop, as C6 checks. It turns on at 18 V and off at 17 V, so a pack the robot has stopped using still feeds it
  until the key is pulled.
- Label both ends of every cable with its joint code.
- Batteries charge outside the robot, in the LiPo bag, never unattended.

## 8. Commissioning

Each step names the command that does it and what must be true before moving on. Software setup is in
`docs/software.md`.

| Step | What | Command | Pass when |
|---|---|---|---|
| C1 | Power board on the bench supply, in three stages. (1) Before first power: the mains checks in section 5, then the tether by meter: red runs from the supply's +V to the XT90's positive pin, and + to - reads open. (2) Board alone: the bench power path (wall, LRS-600-48 on 115 V, tether with its 20 A fuse at the supply end, the 50 A fuse lead, the XT90-S key, the board's battery input), the dump resistor on PRE/DIS_R through its 3 A fuse, on thermal paste on a scrap of aluminium plate on a non-flammable surface (its hot spot reaches 200 C), the CAN hub on can4, a clamp meter on the tether. No actuator and no stop wiring yet. The key is the main switch. (3) The bench stops: the e-stop's second NC and one ST-22 cutoff strapped to the resistor in the timer relay's trigger loop, the RC relay wired as stage 2 decides. The e-stop's first NC stays unwired until C3b wires it to the IMU bridge on the bench; it joins the harness at C6 | `sysid.bench power-setup --channel can4 --source bench`, `sysid.bench power-raw --channel can4 --seconds 120 --out logs/power/c1_raw.csv`, `sysid.bench power-vmbus --channel can4 --motor-power off`, `sysid.bench power-vmbus --channel can4 --motor-power on --no-bridge`, `sysid.bench power-status --channel can4`, `sysid.bench power-clear --channel can4 --no-bridge` | Stage 2, the boot latch: a jumper on the board's e-stop terminal. In DIP MODE 00, then again in MODE 11, key in with the jumper on, pull it after 0.2 s, 2 s and 5 s, and record motor voltage and bit 22 each time. Where motor power stays off, try `power-clear`, then `sysid.bench power-restart --channel can4 --no-bridge` (the control frame's restart byte), then a key cycle, and record which restores it. The answer decides the trigger loop: if a closed input before the receiver links leaves the board unlatched, move the RC relay to COM-NO so losing the transmitter cuts (round-1 PW1); if the board latches a closed input at boot, the fix is a two-stage power-up from a 48-to-5 V converter ahead of the key, the owner's call together with the PC-converter question in `docs/plan.md`. Stage 2, the status bit: with `power-raw` running, switch motor power off and on with `power-vmbus`, then close the e-stop terminal with the jumper, and record which raw status bit follows each. If bit 22 does not follow the jumper, the daemon's stop cross-check needs another signal before C6. Stage 2, actuator faults: once C3 has an actuator on can0, trim the supply past its overvoltage limit with `candump can0` running and record whether the actuator sends a type 21 fault frame unprompted, and the byte order of its fault value (`lowlevel` reads it low byte first). Stage 2, writes: the board's newer manual (V1.5) says parameter writes act only after a power cycle. Until C1 proves otherwise, pull the key for 5 s after every `power-setup` and put it back before any bench test. The discriminating clamp test: `sysid.bench power-clamp-test --channel can4` writes 45.0 V and reads it back (it refuses with a pack fitted). Trim the supply to 52 V: a 5.2 A jump on the clamp meter means the clamp is live. End the dump by trimming down to 45.6 V; abort by the key after 10 s. Repeat after a power cycle, reading back again, and record whether the write took at once or only after the cycle. Finish with `power-setup --source bench`. If the read-back says no reply, record the raw reply from `power-raw` and correct `powerboard.parse_param`. Dump fuse: 20 key-ins do not open it; the clamp test's forced dump does, and note how long it took. Stage 3: both e-stop NC contacts open on a press, by meter; the e-stop, the transmitter's stop switch, switching the transmitter off, and the heat gun on the cutoff each cut the branch outputs. Record how the board recovers from a stop in section 8's recovery table |
| C2 | Power board telemetry | `sysid.bench power-status --channel can4` | Battery volts within 0.5 V of a multimeter. The can4 unplug check needs the daemon, so it is in C7 |
| C3 | Each actuator, alone on the bench: ID, firmware, position range, and the angle after a power cycle away from zero. In order 1 the RS02, RS00 and EL05, one of each arm model; then every actuator as its order arrives | `sysid.bench scan --channel can0`, `sysid.bench set-id --channel can0 --from 127 --to <ID>`, `sysid.bench zero --channel can0 --id <ID>`, power-cycle | It answers on its joint's ID (`docs/img/wiring.svg` lists them). All units of a model run the same firmware: read and record each actuator's version with RobStride's `OTA/OTA.py` from their public repository, and update with it only by its protocol PDF. After the power-cycle it reports a position between -pi and pi. Angle check, on each of the three order-1 models: clamp the housing, tape a pointer to the output, zero it, turn the output 120 degrees by hand, power-cycle, and read the reported angle against the digital angle gauge; again at -120. Each reads within 1 degree of the gauge (an alias is a whole motor turn, 36 to 46 degrees at the output). A model that fails gets zero-pin holes in its arm parts before order 2 |
| C3b | IMU bridge on the bench, order 1: the BNO085 on one ESP32-C3 by I2C, the e-stop's first NC to GPIO 4 with an external pull-up of about 3.3 kohm to 3.3 V (about 1 mA through the contact), the receiver's channel 5 to GPIO 5, USB to the mini PC | flash `lowlevel/firmware/imu_bridge`, then `sysid.bench imu-log --imu /dev/tk1-imu --seconds 1800 --out logs/bench/imu.csv` | Over 30 minutes: 195 to 205 packets per second, no CRC failures, none lost by sequence, longest gap under 20 ms. Tilt the board by hand about each axis: the logged quaternion turns the way the mount in `config/robot.yaml` says. The e-stop flag follows the button and the run flag the transmitter. Pull SDA during a run: record whether packets resume when it is back or the bridge needs a reset. Open and close the port 20 times (short `imu-log` runs) and watch the sequence byte for resets. From this log decide I2C or SPI, and this board or another, before order 2 cuts the battery tray P04 |
| C4 | In order 1: the RS02 on ring X09 with spacer X11, and the legs' spare RS03 on X01. When order 2 brings ring X08 and converter X12: the RS00. When order 4 arrives: one RS06 on ring X07 with spacer X10 | With the output free: `sysid.bench step --channel can0 --id <ID> --model <model> --out logs/bench/<code>_step.csv` and `sysid.bench sweep --channel can0 --id <ID> --model <model> --out logs/bench/<code>_sweep.csv`, then `sysid.fit logs/bench/<code>_step.csv --model <model>`. Then fit X02 and the bar, zero with the bar level (`sysid.bench zero --channel can0 --id <ID>`), hang weights for the stall torque and run `sysid.bench hold --channel can0 --id <ID> --model <model> --torque <stall> --seconds 600 --out logs/bench/<code>_hold.csv`. Stop and recovery record, with `candump can0` logging: during a short `hold`, press the e-stop, release it, run `sysid.bench power-clear --channel can4 --no-bridge`, then `sysid.bench read-param --channel can0 --id <ID> --param CAN_TIMEOUT` and `step` again. Last, drop the loaded bar, press the e-stop, and run `sysid.bench read-param --channel can0 --id <ID> --param VBUS` | `sysid.fit` prints PASS: residual under 10% of rated torque. Under 110 C after 10 minutes at the stall torque (RS03 13, RS06 8, RS02 6, RS00 3.6 N·m; EL05 1.1 N·m is not held here: no bench adapter fits it, so C3 checks it alone and C7 loads it in the arm). During the hold, the actuator's reported torque matches the hanging weight's moment within 10%, which checks the torque constant in `spec/actuators.py`. Rated torque is a short-term rating: `hold` refuses it for 10 minutes on the RS03, RS06 and RS00. Bus stays under 55 V, below the supply's lowest overvoltage trip, and the supply stays on when the loaded bar is dropped and caught. Run the drop twice, once straight after `power-setup` with no key-out and once after one, with `sysid.bench power-log --channel can4 --seconds 120 --out logs/power/c4_drop.csv` running: the motor bus peak says which clamp was live. Record from the stop: the fault bits in the last frames before the cut, the mode after power returns, the watchdog as read back, whether the actuator steps again with no restart, and whether the cut branch answers VBUS at all. If a model fails the fit or the hold twice: return it inside its window, or retrain on the measured model (`docs/software.md`) and repeat C4 |
| C5 | Servos | Every STS3215 ships with the same id. Connect each servo alone to the adapter and run `sysid.bench servo-id --port /dev/tk1-servos --to <ID>`: neck pan 1, neck tilt 2, left gripper 3, right gripper 4. Then with all four connected, `sysid.bench servo-scan --port /dev/tk1-servos`. Then fill `zero_counts` and `direction` in `config/robot.yaml` | The scan finds exactly ids 1, 2, 3 and 4. Each servo reads its zero with its joint at zero. A gripper opens as its angle grows. Worst case for the 12 V rail: with both grippers commanded fully closed on a 4 cm block for 60 s and both neck servos holding, a clamp meter on the servo adapter's 12 V feed reads under 5 A, the DDR-60L-12's rating, its output stays above 11.4 V on a meter, and each servo's temperature in Feetech's FD tool (Windows only: a Windows laptop or virtual machine on the servo adapter's USB) stays under 60 C. If not, record which servo draws it and stop before C7. Before that, 20 key-ins with the servo converter connected leave its 5 A feed fuse whole |
| C6 | IMU bridge, on the stand | flash `lowlevel/firmware/imu_bridge`, run the daemon and tip the top module by hand | First: `status` tilt reads a number within 2 s of start. If it reads null the bridge is silent, not the e-stop: run `stand` and read its reason before touching the stop wiring. Tilt reads under 3 degrees with the torso upright and follows it when tipped. `emergency_stop` is true while the button is pressed, while the transmitter is off or switched to stop, and false only with the transmitter on and at run. The e-stop does not cut the servos' 12 V rail, so software stops them: standing, close a gripper on a foam block and press the e-stop mid-close. The gripper stops where it is and `set_servos` is refused until `stand` succeeds again. Stop paths: standing, press the e-stop. The arms sink under damping, `power-status` shows motor power off within 0.6 s, and `wiring_fault` stays null. Then pull the timer relay's output wire, press again: `wiring_fault` latches. Restore the wire and restart the daemon. Last, with the arms at rest, unplug the timer relay's 5 V supply: motor power goes off at once. Bridge silence: standing, unplug the bridge's USB: the arms sink under damping, the fault says `IMU bridge silent`, motor power stays on and `wiring_fault` stays null. Replug: `stand` succeeds with no restart. After an e-stop press, release it and call `stand`: the refusal says "motor power is off: the power board latched the stop", and a CAN bus fault, if one shows, is named as following from the cut, never on its own. Then `power-clear` and `stand` again. RC loss at the bridge: holding run, pull the receiver's signal wire to GPIO 5: `emergency_stop` goes true within 0.1 s and stays true. Flashing the bridge needs `rc_input.h` beside `imu_bridge.ino` |
| C7 | Top half on the stand. Before the packs go in: section 11's arrival checks recorded in `logs/power/packs.csv` and the Class T pack fuse in the fuse lead | First motion, before the daemon, one arm joint at a time with the arm supported and nothing within reach: `sysid.bench zero --channel <bus> --id <ID>` with the joint at its zero, then `sysid.bench sweep --channel <bus> --id <ID> --model <model> --seconds 10`; each joint sweeps smoothly, with no fault, the way the simulation turns it. Then daemon `--real` (it reports `stand`), `stand`, then the MCP server and a model driving it. Then tethered (section 12), with `sysid.bench power-log --channel can4 --seconds 1800 --out logs/power/tethered.csv` running beside the daemon. Last, standing with both arms held out, unplug one arm's trunk at the CAN hub and read `status`. Then the frozen daemon, standing with both arms held out and nothing within reach: start `candump -L can2 can3 > logs/power/c7_freeze.log`, film both arms at 240 fps with the terminal in frame, run `kill -STOP $(pgrep -f lowlevel.daemon)`, wait 5 s, run `kill -CONT $(pgrep -f lowlevel.daemon)`, then `status` and `stand` | Arms reach where they are sent within 1 cm. "Pick up the red block and put it on the green pad" succeeds 7 times in 10. The phone shows the face the model asks for, and `look("rear")` shows the room behind. Tethered, a 30-minute pick-and-place session runs off the bench supply: the log's input never falls below 43.2 V, the stand threshold, neither voltage rises above 55 V when the arms brake, no power board fault appears, and the supply never trips. Keep the log: its mean and peak current are the top half's first measured draw. With the trunk pulled, `status` says `damping` within 0.1 s and its fault names that arm's CAN bus or joints, `loop_error` stays null and the daemon keeps answering. The other arm lowers slowly under damping. With the cable out, `stand` is refused and names that arm's joints; with it back, `stand` succeeds with no daemon restart and every arm joint reports enabled. If `stand` names an actuator fault instead, record the fault bits and restart the daemon. Hold the unplugged arm: its actuators go limp on their own watchdog. With the daemon running and the robot standing, unplug can4: within 3 s `status` says `damping` with a fault naming lost power board telemetry, and `stand` is refused until it is back. Mid-reach, the model calls `stop`: the arms damp, the gripper holds, the running skill ends, and `stand` recovers. Over the 30-minute session, `status` keeps `loop_overruns`, `log_dropped_chunks` and `tick_gaps_over_20ms` unchanged, `log_error` null and `power_board.faults` empty. Frozen daemon: the log holds no frame from the host between the two kills, and on the video every arm joint goes limp within 0.1 s (24 frames, the actuators' CAN watchdog) of the prompt returning from `kill -STOP`. A joint that holds longer has the wrong watchdog: stop and read its 0x7028 with `sysid.bench read-param --channel <bus> --id <ID> --param CAN_TIMEOUT`. After `kill -CONT`, `status` says `damping` with a fault the gap explains (no command, no feedback, or power board telemetry), `loop_error` stays null, `power_board.restarts` may rise by one (the board monitor sends its setup again after any silence), and `stand` succeeds with no daemon restart, after at most one waking answer, with every arm joint enabled |
| C8 | Wheeled base, if built | daemon `--real` (it reports `wheels`) | Drives 3 m and back on the floor within 10 cm. A trip at full speed coasts to a stop |
| C9 | One leg on the leg hanger plate in the hoist, then both legs in the hoist. The daemon runs only with both legs answering (a partly answering legs module is a wiring fault), so the single leg is checked joint by joint with the bench tools | One leg, each joint free in the hoist: `sysid.bench zero --channel <bus> --id <ID>` with its zero pin or gauge in, then `sysid.bench sweep --channel <bus> --id <ID> --model <model> --seconds 10`. Both legs: zero every joint (section 6), daemon `--harness`, `stand`, then `walk`. Then, standing with the feet clear of the floor in the hoist, the frozen-daemon check as in C7, with `candump -L can0 can1 > logs/power/c9_freeze.log` | One leg: each joint sweeps smoothly with no fault and its direction matches the simulation. Each joint moves the way the simulation does. Squat torques within 20% of `tools.torque_check`. Phone tracking: with the robot hanging just clear of the floor, roll the hoist 0.5 m by hand along a tape measure; the phone's tracked displacement agrees within 2 cm, which proves the ARKit axes and the camera offset in `spec.robot.PHONE`. Walks 5 m ten times with the hoist rope slack. Frozen daemon, as in C7: every leg joint goes limp within 0.1 s of `kill -STOP`, and after `kill -CONT` `stand` recovers with no daemon restart. Run it with the feet clear of the floor, never standing on them |

The robot comes alive only by hand: the daemon never starts at boot.

`status`, `stand`, `stop` and `walk` in this section are the operator client talking to the running daemon:

```sh
uv run --frozen python -m lowlevel.client status
uv run --frozen python -m lowlevel.client status --watch --keys safety,fault,loop_overruns,log_dropped_chunks
uv run --frozen python -m lowlevel.client stand
uv run --frozen python -m lowlevel.client stop
uv run --frozen python -m lowlevel.client walk --forward 0.2 --seconds 5
```

It exits 0 when done, 1 when refused (it prints the reason) and 2 when the daemon does not answer.

**Recovering from a stop.** What stopped the robot decides what to do; `status` and `stand` say which.

| What stopped it | What `status` and `stand` say | What to do |
|---|---|---|
| The model's `stop` | Fault `stop requested`, motor power on | `stand` |
| The IMU bridge went silent | Fault `IMU bridge silent`; `stand` names the bridge | Replug its USB (or fix the flash or udev rule), then `stand` |
| E-stop, RC stop or a hot dump resistor | Motor power off: `stand` says the power board latched the stop, and names any CAN bus fault as following from the cut | Fix the cause, release the e-stop, switch the transmitter on and to run, then `sysid.bench power-clear --channel can4`. If it reports motor power on, `stand`. If still off: stop the daemon, pull the XT90-S key for 5 s, put it back, start the daemon, `stand` |
| An actuator reports a fault after a cut | `stand` names the joint and its fault | Record the fault bits, then restart the daemon |

`stand` may first answer that it is waking the actuators after a power cut: call it again. `power-clear` reads both
stops before it sends anything, through the daemon's `status` while the daemon runs and from the IMU bridge otherwise,
and refuses with nothing sent while either still reads as a stop. Before C6 fits the bridge, check both by eye, add
`--no-bridge` and type `released` when it asks. Pulling the key also cuts the mini PC, so stop the daemon first to
keep its logs; never pull it after a model's `stop`, which needs only `stand`. If C1 shows `power-clear` never works,
move the PC's converter ahead of the key (the last row of `docs/plan.md`'s "What only hardware can prove"). A `wiring_fault` in
`status` is different: fix the stop wiring, then restart the daemon.

## 9. Gates

Spend on the next order only after the gate before it passes.

- **Bench gate (C1 to C4):** only what order-1 hardware runs, with no daemon. C1's boot latch, status bit and
  clamp tests recorded; `sysid.fit` prints PASS for the RS02 (residual under 10% of rated torque); no overheating
  after 10 minutes at the stall torque; the regen clamp holds through C4's drop and catch; C3's angle check passes on
  the RS02, RS00 and EL05; and C3b's 30-minute bridge log passes. Checks that need the daemon (the can4 unplug, the
  trunk pull, the model's stop) are in C6 and C7. Then place order 2.
- **Top-half gate (C5 to C7):** on the stand, a model driving it over MCP picks and places on command 7 times in
  10, and the e-stop and RC stop both damp it at once and cut motor power about 0.3 s later, with `wiring_fault`
  null. Then place order 4.
- **Legs gate (C9):** the phone's tracked displacement matches a tape measure within 2 cm over 0.5 m, the robot walks
  5 m ten times in a row in the hoist with the rope slack, then "bring me the bottle" from 3 m succeeds 7 times
  in 10.
- **Wheels gate (C8), only if the optional wheeled base is built:** drives to a table 3 m away and picks up the
  bottle, 7 times in 10.

## 10. Workshop hoist

A rolling frame of 2x4s and a 2x6 from a home centre, built before the top half arrives. The robot hangs from it by
its two eye bolts on a spreader bar, chains, a rope over a pulley and a cleat: raised with its feet clear while it is
built and zeroed, and lowered with 50 mm of slack while it learns to walk. A plywood hanger plate bolts onto the
pelvis plate in the torso's place so the legs can hang from it too. Cut list, shopping list, steps, the drop test to
run before the robot ever hangs from it, and the clearance checks are in [fixtures.md](fixtures.md), generated by
`tools/fixtures.py`.

## 11. Battery rules

- Two 6S packs in series: 50.4 V full, 44.4 V nominal. The robot refuses to stand below 43.2 V and drops
  to damping below 40.8 V. If the pack stays under 40.8 V for 60 s, the daemon switches motor power off at the
  power board and `status` says to pull the key. Pull the XT90-S key then: the computer, cameras and servo converter
  still draw about 30 W, and the board's own cutoff is 20 V (1.67 V per cell), so a pack left in drains towards
  damage in 10 to 30 minutes. Charge both packs before the next run; `stand` names the cut until then.
- On arrival, inside the seller's return window and before C7 fits them: on the charger, record each pack's cell
  voltages and internal resistance in `logs/power/packs.csv`. Reject a pack that is puffed or dented, has a cell
  outside 3.7 to 3.9 V, cells more than 0.03 V apart, or a cell 1 mohm above the pack's lowest. Balance-charge
  both, storage-charge them, and keep them as a pair: they charge, run and rest together.
- Before every fit, meter both packs: within 0.1 V of each other, or balance-charge both first. A stored pack in
  series with a full one reads 48 V and passes the stand check, and the weak pack can reach 2.8 V per cell before
  the 40.8 V trip. While the packs are in, a balance-lead alarm set to 3.3 V per cell sits on each. That is under
  the trip's 3.40 V per cell, so on a balanced pair the daemon's damped stop at 40.8 V always comes first, and an
  alarm means one pack is lower than the total shows. When one sounds, do not pull the key first: that drops the
  actuators limp with no damping and cuts the PC with the daemon running. Call `stop`, lower the arms or let the
  hoist take the robot, stop the daemon, then pull the key. C7b checks that a run down to the 40.8 V stop on
  balanced packs ends with no alarm.
- The pack fuse is a Littelfuse JLLN050 Class T in an LFT300601C block, fitted in the fuse lead in place of the
  order-1 MAXI before the packs go in. Twelve cells at 1.5 to 3 mohm (one buyer measured 1.5 to 2.3 mohm on a
  Turnigy 5000 mAh 6S 40C) plus about 5 mohm of leads give 50.4 V / 0.023 ohm = 2.2 kA, down to 1.2 kA. The MAXI
  breaks 1 kA at 58 V and a Blue Sea MRBF 2 kA; the JLLN050 breaks 20 kA at 160 V DC. Write the fault current
  from the measured resistances into `packs.csv`. The MAXI stays the bench fuse: the supply limits a fault to 18.75 A.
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
- Switch off: key out, supply off at the wall. Plug the tether in, switch the supply on, then put the key in. Strap
  the lead to the stand column so a tug pulls on the stand, not on the connector.
- Leave the supply at its factory 48.0 V, with its input switch on 115 V. The power board stops a regen dump only
  once the bus is back under the clamp setting plus 2 V, so a supply turned up past 50 V would keep a started dump
  running into the resistor.
- The power board's regen clamp is what protects the supply when an arm brakes. The supply cannot take current
  back, and its overvoltage trip sits anywhere from 55.2 to 64.8 V (Mean Well's datasheet, 2025-09-12). It latches:
  it stays off until switched off at the wall and on again. Set for 48 V, the clamp dumps from 54 V, under that
  trip. C1 sets it so on this supply, and C4 proves it by dropping and catching a loaded bar.
- **Tell the robot it is tethered.** Set `power_source: bench` in `config/robot.yaml` before starting the daemon. It
  then writes the 48.0 V setting, so the board dumps from 54 V, under the supply's lowest trip. It reads the input
  first. Above 49 V a pack must be fitted, and a full pack would hold the bus above the dump's 50 V stop point, so the
  resistor would dump until the pack is flat. With no reading it cannot check. In both cases it writes the pack
  setting and refuses to start. Set it back to `pack` before the packs go back in. If that is forgotten, a charged
  pack makes the daemon refuse, and a pack under 49 V runs safely on either setting.
- **Pull the key for 5 s after the setting changes.** The power board's newer manual (V1.5) says parameter writes act
  only after a power cycle, and the daemon writes the setting at every start. Until C1 proves writes act at once, on
  every change between `pack` and `bench`: start the daemon (it writes the new setting), stop it, shut the mini PC
  down, pull the key for 5 s, put it back, start the daemon again. Without that the first tethered session clamps from
  56.4 V, above the supply's lowest trip, and the first pack session after a tether clamps from 54 V with a full pack
  resting at 50.4 V, above the 50 V stop point, so a dump that started would not end.
- The e-stop and the RC stop act on the power board, so they cut the actuator branches exactly as they do on the
  packs. Keep both within reach whenever it moves.
- The robot reads the supply as its pack. A steady 48 V clears the 43.2 V stand threshold and the 40.8 V damping
  threshold in `lowlevel/safety.py`, and no other code estimates charge. The supply gives 12.5 A, 600 W. Asked for
  more, it limits current and the voltage falls, so the robot drops to damping below 40.8 V; after 3 s of overload
  the supply shuts down and latches as it does on overvoltage. Nobody has measured the top half's draw yet: C7 logs
  it.
- With no pack in the robot, the rule to pull the XT90-S key whenever nobody is next to it does not apply. The
  e-stop and the RC stop still go with it: within reach, the transmitter on, whenever it moves.
