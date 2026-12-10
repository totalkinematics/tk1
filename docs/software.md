# tk1 software

Two machines. The robot's mini PC runs the daemon, the skills and the MCP server. The station runs the MCP client
a model drives the robot through (Claude Code, or any other), the CAD, the simulation, KineBench and training: this
MacBook now, an M1 Mac mini (8 GB is enough) later.

```
model ──MCP over SSH──> mcp_server ──> skills ──RPC on localhost──> lowlevel.daemon ──> safety supervisor ──> CAN, IMU, servos
```

Only the daemon touches hardware, and only `lowlevel.safety.SafeRobot` builds actuator commands.
`tests/test_safety_boundary.py` fails the build if anything else reaches the raw actuator interface.

## On the laptop

```sh
uv sync --extra cad --extra train
uv run python -m tools.fetch_vendor
TK1_REQUIRE_CAD=1 uv run pytest                  # over 1,500 checks, a few minutes
uv run python -m tools.torque_check              # static torque gate on the CAD masses
uv run python -m tools.walk_eval                 # the shipped policy, through the real control stack
uv run python -m mujoco.viewer --mjcf assets/tk1.xml   # look at the model
```

### Run the whole stack in simulation

```sh
uv run python -m lowlevel.daemon --sim --body stand   # simulated robot in real time, on localhost:8765
                                                      # --body stand, wheels or legs (the robot detects its own)
TK1_SIM=1 uv run python -m mcp_server.server   # in a second terminal, or as an MCP client's server
```

With `TK1_SIM=1` the `look` and `locate` tools render the simulated cameras, the phone's rear view included.

### KineBench

```sh
uv run python -m kinebench validate                    # every task: the oracle passes, a null agent fails
uv run --extra bench python -m kinebench run --agent claude:claude-opus-5-5@high --seeds 5
```

`docs/kinebench.md` explains the tasks, the agents and the scoring.

### Train a walking policy

```sh
uv run --extra train python -m sim.train.train --run walk --iterations 3000
uv run python -m tools.walk_eval --policy assets/policies/walk.onnx
```

This trains on the laptop's CPU through MuJoCo's batched rollout, about 1.3 s per iteration of 2048
environments on an M-series Mac. `--resume logs/train/<run>/model.pt` goes on from a checkpoint, with its optimizer,
and `--minutes` stops a run cleanly, so a long run can be trained in pieces. The shipped policy was not trained from
zero: it was fine-tuned at 21.75 kg from the policy before it, with `--std` holding the exploration noise at 0.3
and then 0.15 (left to learn its own noise, a warm start stands at zero command with its knees and hips on their
stops). The policy's observation, action scale and joint order are imported from
`lowlevel/control.py`, so training and the robot cannot disagree. After bench system identification (C4),
`sysid.fit` writes each measured model to `assets/actuator_models_<date>.json`. The simulator reads only
`assets/actuator_models.json`, so a bench command never changes the simulation under the shipped policy. To train on
the measurements, copy the dated file to `assets/actuator_models.json` and retrain: training writes
`assets/policies/<run>.trained_on.json` beside the ONNX, the actuator dynamics it used, and `sysid.fit` judges the
next actuator against that record; and `assets/policies/<run>.trained_model.json`, the body masses, inertia table and
physics options it was trained and gated on, from which `sim.model.trained_model_drift()` lists how the model has
moved since. Commit the four files together. Retrain then, and again whenever the weighed masses differ from the CAD by more than 10%.

## On the robot's computer

Ubuntu 24.04 LTS on the N100 mini PC. Create a user `robot`.

```sh
sudo apt install -y git can-utils stress-ng
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone <this repo> ~/robot && cd ~/robot
uv sync --frozen --extra vision         # once, and again after every git pull: the service runs .venv/bin/python
                                        # itself and never syncs the environment
uv run python -m tools.fetch_vendor     # not needed to run, but keeps the tests whole

sudo cp config/80-can.network /etc/systemd/network/ && sudo systemctl enable --now systemd-networkd
sudo cp config/99-tk1.rules /etc/udev/rules.d/ && sudo udevadm control --reload && sudo udevadm trigger
sudo usermod -aG dialout,video,audio robot   # serial ports; cameras; speakerphone (the MCP server runs over SSH)
sudo install -d -o robot -g robot /var/lib/tk1   # persistent power-board key-cycle-owed record across restarts and bench writes
sudo cp config/tk1-daemon.service config/tk1-daemon-harness.service /etc/systemd/system/ && sudo systemctl daemon-reload
```

`config/robot.yaml` ships with `lower: stand`. Set it to the lower module fitted (`docs/build.md` section 6).

Tests on this computer: `uv run --frozen pytest`. The driver, safety, skills and MCP tests run; the tests that need
CadQuery, which the `vision` extra does not install, are reported as skipped (`tests/conftest.py`). The run ends
with passes and skips and exit status 0, and it is the only place the Linux-only parts (SocketCAN, the actuator
lock, real-time scheduling) can be tested.

Check: `ip -details link show can0` reports `bitrate 1000000` for can0 to can4, and `ls -l /dev/tk1-*`
shows both serial devices. If a udev ID differs on your units, `udevadm info -a -n /dev/ttyACM0` prints
the real one.

Timing check, on arrival and inside the PC's return window (`docs/build.md` section 2). It runs the simulated robot
under the daemon unit's own user, priority and real-time limit, stands it, steps it for ten minutes while polling
status at the skills' rate, and prints one PASS or FAIL. Above the verdict it prints what python-can costs a tick on this machine (22 sends and their replies on `vcan0`), which the simulated robot leaves out, and the tick budget: `tick_busy_p99_ms` (the daemon's own work, physics left out) plus that CAN cost. It fails above 3 ms, 0.75 of the 4 ms period, and is inconclusive without `vcan0`. Write both lines in the arrival record:

```sh
sudo cp config/tk1-timing.service /etc/systemd/system/ && sudo systemctl daemon-reload
sudo modprobe vcan && sudo ip link add vcan0 type vcan && sudo ip link set vcan0 up   # for the CAN cost in the tick budget
sudo systemctl start tk1-timing
stress-ng --cpu 3 --taskset 0-2 --timeout 660s &
uv run --frozen python -m tools.timing_check
ps -eLo tid,cls,rtprio,psr,comm | grep FF     # one line: the control thread, on core 3
grep VmLck /proc/$(systemctl show -p MainPID --value tk1-timing)/status   # the daemon's locked memory, not 0 kB
sudo systemctl stop tk1-timing
```

Do not start the daemon from a shell for this: a shell's real-time priority limit is 0, the kernel refuses the control
thread's SCHED_FIFO, and the check then times an unprioritised thread.

RealSense: install `librealsense2` and `librealsense2-utils` from Intel's apt repository. The Python binding,
`pyrealsense2`, is in the lock under the `vision` extra (Linux only), so `uv sync --frozen --extra vision` installs
it and a later sync cannot remove it; check with `.venv/bin/python -c "import pyrealsense2"`.
`rs-enumerate-devices -c` prints the camera's USB type and extrinsics, which C7a reads.
Voice: `sudo apt install espeak-ng alsa-utils`, and optionally Piper and whisper.cpp with the models named in
`skills/speech.py`.

### IMU bridge firmware

`arduino-cli`, with the ESP32 core and the three libraries at the versions the sketch last compiled against. The
board is the ESP32C3 Dev Module with USB CDC On Boot enabled, which is what the FQBN says:

```sh
arduino-cli core install esp32:esp32@3.3.12 --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli lib install --no-deps "Adafruit BNO08x@1.2.7" "Adafruit BusIO@1.17.4" "Adafruit Unified Sensor@1.1.15"
arduino-cli compile --fqbn esp32:esp32:esp32c3:CDCOnBoot=cdc lowlevel/firmware/imu_bridge
arduino-cli upload --fqbn esp32:esp32:esp32c3:CDCOnBoot=cdc --port /dev/tk1-imu lowlevel/firmware/imu_bridge
```

The three headers beside `imu_bridge.ino` (`rc_input.h`, `debounce.h`, `reports.h`) compile with it. Their logic is
tested on the laptop (`pytest tests/test_bridge_rc.py`). No test compiles the sketch: it was compiled by hand with
these versions on 2026-11-21 (335,406 bytes, 25% of the flash), and C3b's flash is its first run on hardware. With
USB CDC On Boot left disabled the sketch compiles and the bridge sends nothing over USB. The sketch calls three
functions of the sh2 driver inside Adafruit's library directly (`sh2_setSensorCallback`, `sh2_service`,
`sh2_decodeSensorEvent`), so a compile error there after a library update is the place to look: change a version
here only together with a compile. A bridge flashed before `reports.h` existed must be flashed again: the old sketch could send
a stale gyro.

### Running

```sh
sudo systemctl start tk1-daemon          # hanging in the hoist with the feet clear (C9): tk1-daemon-harness instead
uv run --frozen python -m lowlevel.client status
uv run python -m mcp_server.server            # the MCP client starts this itself, over SSH
```

The client also takes `stand`, `stop`, `walk`, `arm-walk`, `level-imu` and `clear-parked`; `docs/build.md` section 8 lists them.

Commissioning checks by hand, with no MCP client connected (one process at a time streams the cameras):
`uv run --frozen python -m skills.check reach`, `locate`, `look`, `phone-track`, `phone-status` and `coast`, each with `--help`. They drive the
robot the MCP tools drive and print the numbers C7, C7a and C9 ask for (`docs/build.md` section 8). Against
`lowlevel.daemon --sim`, set `TK1_SIM=1` first, as for the MCP server.

Stopping: `sudo systemctl stop tk1-daemon` damps every joint for 2 s, then resets the actuators and saves the last
part of the run log. After those 2 s the arms are limp, so support them or let them sink first. The next `stand`
holds the arms where they rest; it does not swing them to the hanging pose. The units run the checkout's
`.venv/bin/python` directly with `KillMode=mixed`, so the daemon gets the stop signal once.

By hand, for debugging only: `.venv/bin/python -m lowlevel.daemon --real --no-realtime [--harness]`. A shell's
real-time priority limit is 0, so without `--no-realtime` the start is refused, and with it the control thread has no
priority and no core of its own: never judge a walk on it. Ctrl-C, SIGTERM and SIGHUP (a dropped SSH session) all end
it through the same 2 s stand-down.

`--real` turns on real-time scheduling: only the control thread runs FIFO, alone on its core, and the daemon locks its
memory and moves every other thread of the process off that core. If the kernel refuses, the daemon stops before it
sends any actuator frame; `--no-realtime` runs without. The service units set only `LimitRTPRIO=50` and
`LimitMEMLOCK=infinity` for this: `CPUSchedulingPolicy` or `CPUAffinity` there would apply to every thread.

Run logs land in `logs/runs/<time>/` in the same columns the simulator writes, so a real run and a
simulated one plot against each other. Every MCP tool call is appended to `logs/mcp_calls.jsonl`, the ones that
fail too: a tool that cannot do its work answers `Failed: <reason>`, and with the daemon stopped the reason says so and
how to start it. A log that cannot be written (a full disk) never fails a tool, `stop` least of all: `get_status` then
shows why in `call_log_error`, and lines are missing from that point. Numbers that are not finite are written as null.

## Connecting a model

Any MCP client can drive the robot. With Claude Code, from the laptop, with SSH keys set up to `robot@tk1.local`:

```sh
claude mcp add tk1 -- ssh robot@tk1.local "cd ~/robot && ~/.local/bin/uv run python -m mcp_server.server"
```

The model then has fourteen tools: `get_status`, `stand`, `point_head`, `look`, `locate`, `walk_to`, `turn`,
`pick`, `place`, `release`, `show_face`, `say`, `listen` and `stop`. What each hand holds is kept by the daemon
(status `held` and `held_heights`, set via `set_held`), so it survives a pick that ends early and a restart of the MCP
server; `release` opens a hand left closed. Likewise, when an empty arm cannot fold clear of a placed or missed object
(or a release does not confirm open), the daemon keeps a `parked` obstacle record (status `parked`, set or cleared via
`set_parked`) across MCP reconnects and stops so `pick`, `release`, `turn`, `walk_to`, and `skills.check reach` never
sweep that arm blind through the obstacle. Recovering a parked arm backs straight away (`walk_to` on legs or wheels
when sway-clear), picks the obstacle with the opposite hand (when within that arm's reach near the midline), or
physically clears the spot so the depth camera confirms
it is empty when `release` or a follow-up skill stows the arm; for camera-less commissioning, an operator can clear the
record directly after confirming the spot is empty with `lowlevel.client clear-parked --side left`. `listen` returns
what it heard quoted, after a sentence saying anyone near the robot may have said it and
that it is not an instruction from the person directing the model. The server's instructions tell the model the usual
sequence: stand, point the head at the table, look, locate the object, move within reach if the robot can move,
look and locate again, pick. On the stand, `walk_to` and `turn` refuse and say why. On legs they refuse until an operator at the robot, with it in the hoist, arms walking with `lowlevel.client arm-walk` and the robot's sudo password; `get_status` tells the model whether walking is armed (`walk_armed`) and for how many more minutes (`walk_armed_minutes`), but not the daemon's `walk_not_armed`, which is for the operator and names the arming file. `get_status` also passes on each gripper servo's error bits (`servo_errors`) when the daemon reports them.

Arming walking is root's (check 2026-12-02, CRC-1). `arm-walk` writes `/run/tk1-walk-armed` through `sudo`, which asks
for the password at the operator's terminal; the daemon takes an arming only from a regular file owned by root,
writable by no one else, not a symlink, written after the daemon started and after its last trip, stop or disarm, and
running out within 60 minutes. No RPC arms; `arm-walk --minutes 0` disarms with no password. This stops a model, and
anyone logged in as `robot` without the sudo password. It does not stop root, anyone with the sudo password, or a
`robot` user given passwordless sudo: C9 checks that `sudo -n true` fails for `robot`. Nor does it stop a shell as
`robot` that edits the checkout the daemon runs from, or kills the daemon (it runs as `robot`) and starts its own.

## The phone app

`ios/TK1Face` is the iPhone's app: the robot's face, and its cameras and depth for the robot. It listens on TCP
port 8766 and advertises itself over Bonjour as `_tk1face._tcp`, listens again 2 s after its listener fails (the port
taken, the network gone), answers each connection's requests one at a time and in order off the thread that draws the
face, and cuts a connection whose request runs past 64 kB without ending.

```sh
brew install xcodegen && cd ios && xcodegen     # makes TK1Face.xcodeproj
open TK1Face.xcodeproj                          # choose your team under Signing, run on the iPhone
```

Join the phone to the robot's network, then point the robot at it with `TK1_PHONE=<phone address>` in the MCP
server's environment. The default, `tk1-face.local`, is a name the phone answers to only if it is its own: name the
phone `tk1-face` (Settings, General, About, Name), open the app, and run `getent hosts tk1-face.local` on the robot's
computer. If that prints no address (iOS 17 and later may not answer), give the phone a fixed address on the router and
set `TK1_PHONE` to it. The app's Bonjour service, `_tk1face._tcp`, is not looked up. The name is looked up off the walking thread from the moment the server makes the phone; the first call to find the lookup still running waits 0.1 s for it and later ones fail at once until it ends, and a name that resolves to nothing counts as missing for 10 s while it is looked up again. The screen faces forward and shows what `show_face` asks for (a caption of at most 120 characters). The app draws its face one way up only, the way the phone is mounted: USB-C end on the robot's left. A face drawn upside down means the phone is in its frame the wrong way round, and the robot then takes no pose and no rear depth from it (`phone-track` says `upside down`), as ARKit's axes are the phone's own and would turn the odometry and the rear view with it. After an interruption (the app leaving the screen, a call) the app lets ARKit relocalize, which reads as limited tracking (walk_to dead-reckons), and starts a new ARKit world under a new name after 10 s without it or after a session failure; the robot takes no pose from a new world while it is reading poses, so no walk mixes two. The
rear cameras look behind the robot: `look("rear")` is their view, `walk_to` checks behind with the LiDAR when backing
up, but sees only things above about 0.8 m (it levels the head to back up more than 0.2 m; without the phone it backs
up at most 0.2 m per call), and steers on ARKit's tracked position instead of dead reckoning. Without a phone, `show_face` and `look("rear")`
say none is fitted and everything else runs.

## Where the limits live

| Limit | Value | Enforced in |
|---|---|---|
| Walking speed | 0.3 m/s forward, 0.15 m/s sideways, 0.6 rad/s turning | `lowlevel/control.py` `MAX_SPEED` |
| Driving speed | 0.5 m/s, 1 rad/s, ramped at 0.5 m/s² and 1.5 rad/s² | `lowlevel/control.py` `Wheels` |
| Wheels on a trip | coast, not brake, so a stop cannot tip the robot | `lowlevel/safety.py` `COAST_KD` |
| Distance per walk call | 2 m; there within 3 cm of the goal by its own reckoning (without the phone it counts the legs' forward travel at `GAIT_FORWARD`, 1.07 times the speed commanded, which lands the simulated gait within 4 cm short to 2 cm long on 0.3 to 2 m; C9 measures the real gait and sets it) | `skills/robot.py` |
| Stop when something is in the way | 3 cm to 1.15 m above the floor, within 0.4 m of the toes (heels backing up) and 0.25 m of the middle of the way (a lane that slants toward a goal to the side), short of the walk's end plus 0.1 m; walking forward with empty hands (or carrying an object whose known bottom clears the table), plus 2 cm for the face of a wide work table 0.45 to 0.62 m high, judged in 5 cm strips across the way, so a box or floor post in front of a table or an overhanging bar above it (even behind a cup) still stops it 0.1 m short. As a walk stops the torso leans up to 4 cm past the toes and the head up to 8.5 cm (simulation, 0.5 to 2 m walks), so the 2 cm line is for the work table and small grounded tabletop objects only. Ahead: one look with the head level before the walk for things 0.63 to 1.15 m up, which misses one already within about 0.5 m (0.96 m for one only 0.63 m up), and the walk does not start if the head did not come level, the lane to a goal off to the side leaves that view, or most of the upper or the lower half of the lane's band 0.85 to 1.15 m up is unread; if that level look sees a narrow 0.63 to 0.76 m object near the walk's end outside the tilted view's corridor whose table support is clipped off the bottom of the frame, it takes an aimed confirmation look to verify direct table support before starting (failing closed if unread or unsupported); then the depth camera with the head fully down, floor seen from 0.26 m ahead of the hips (0.23 to 0.29 m across the colour field's tolerance and the head's 0.02 rad in tilt and pan), things above 0.6 m only in the middle and late, nothing above 0.9 m. Sideways: up to 0.15 m unchecked; further aside only less than 45 degrees off straight ahead and as far round as the camera at full tilt sees the slanted lane (about 25 degrees). Behind: phone LiDAR with the head level, nothing under about 0.8 m seen; without it at most 0.2 m back per call. A turn steps back onto its spot unchecked, at most 0.1 m. A walk stops for a phone pose that jumps further than the legs can move between reads, or than they were told to (a read that hangs allows only what is left of the legs' velocity hold through it and the gait's coast after it, once), and a walk, a side step included, stops 0.1 m past its goal along the way it set out, or once it has been told to step 0.1 m back behind where it started, whatever the position reading says, rather than walk the other way | `skills/robot.py` |
| Grasp | standing still, within reach, 0.5 kg | `skills/robot.py` |
| Joint ranges, torque, speed, temperature | from `spec/robot.py` and `spec/actuators.py` | `lowlevel/safety.py` |
| No command for 50 ms | damping; each actuator's own CAN watchdog (100 ms, read back before every stand) if the daemon stops sending | `lowlevel/safety.py`, actuator firmware |
| Tilt over 45 degrees | damping | `lowlevel/safety.py` |
| An arm held back or knocked | an arm joint short of its command and not moving for 0.5 s, or faster than 4.5 rad/s: damping of every joint, the legs too, so on legs the robot sags into the hoist (to be decided before C9) | `lowlevel/safety.py` `_arm_blocked` |
| Overload | each joint's use of the vendor's overload curve: damping at 0.8 of the allowance, no new walk above 0.5 (`walk` says how long to stand first); `status` shows every joint's share as `overload` | `lowlevel/safety.py` |
| Coming still after a walk | the stand hold is taken once the legs are still; if they are not within 3 s of the last command, `stand` fails naming the stillness gate and the robot stays on the walking policy. `status`: `settle_wait`, `settle_last` | `lowlevel/safety.py` `still_timeout`, `lowlevel/control.py` |
| Battery | no standing below 43.2 V, damping below 40.8 V, motor power off at the board 60 s after a reading below 40.8 V and held off until a trusted reading of 43.2 V or more arrives. Before C2 sets `lowlevel.powerboard.VOLTS_ORDER_VERIFIED = True`, 16-bit byte-swap alias bands (22 narrow bands every 2.56 V across 15.36 to 69.39 V, such as 43.52-43.79, 46.08-46.35, 48.64-48.91, and 51.20-51.47 V, whose swapped bytes land in 0 to 70 V) stay `voltage_untrusted` until a non-alias frame proves `VOLTS_ORDER`: untrusted readings never clear a latched battery cut, refuse standing/`power-clear` (which shares a running daemon's session proof; standalone `power-clear`/`power-vmbus on`/`power-restart` have no session state and check a single snapshot) and trip when their swapped voltage is below 43.2 V / 40.8 V, and on `power_source: bench` refuse the 48.0 V clamp when their swapped voltage exceeds 49.0 V. Out-of-range telemetry also holds `voltage_untrusted` until 0.8 s of unbroken in-range readings arrive. The board is asked for its status after 2.2 s without a report; 3.0 s without one damps | `lowlevel/safety.py`, `lowlevel/powerboard.py` |
| Dump resistor hot (cutoff 1) | ten open bridge packets in a row (50 ms) damp; motor power off at the board if it still reads open 2 s later | `lowlevel/safety.py`, bridge firmware (three samples in a row) |
| Emergency stop and RC failsafe | motor power cut in hardware | power board |

`Limits` is a frozen dataclass and the RPC has no method that changes it. A test proves both.
