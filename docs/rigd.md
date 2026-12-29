# Rigd

Rigd gives the agent two SocketCAN interfaces and three V4L2 capture nodes. It runs a CPU model, an Isaac Sim 6.2 scene, or a physical CAN bridge behind those interfaces. The agent can use an SDK or send raw CAN frames. The TCP listener exposes read-only status. Episode administration and collection use private filesystem sockets.

**Treat the hardware paths as experimental.** The supplied geometry, camera calibration, joint convention, gains, contact thresholds, firmware version and reply delay are provisional. The real rig has not passed hardware acceptance. In particular, a software hold can fail if the process, bus or motor power fails. A supported arm and an attending operator with an independent physical e-stop plan are necessary. Disabling can drop an arm.

See the [verification scope and deployment assumptions](confinement.md) for the
digital isolation result and the [guarded CAN proof](rigd-can.md) for its wire
contract. Neither one certifies the physical system.

## Changing safeguards

Rigd's software safeguards are under active development. Owen Karmel can
authorize changes to individual checks, including enabling or disabling
them on the physical backend. A direct request from Owen covers the
specified change. The [contributor guidance](../AGENTS.md) describes how
to handle scope and verification. Live trials still follow the operating
procedures below.

## CPU checks

From the repository root, use a Linux environment with Python 3.12, iproute2, util-linux and curl. A minimal install for these checks avoids the training dependencies.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install numpy 'pillow>=10.4' pyyaml mcap pyroute2 pytest motorbridge==0.6.1
python -m pytest -q tests/test_rigd.py tests/test_rigd_access.py
scripts/rigd-smoke.sh
scripts/rigd-redteam.sh
```

The scripts create isolated user, mount and network namespaces. The first runs discovery, exercises 14 motors at 200 Hz, reports response latency, collects an episode, resets and checks a successful touch. The second connects real SocketCAN sockets to virtual peers, tests forbidden frames, full-range gains, command silence and sustained heat, and checks the forwarded bytes. It cannot establish physical safety.

For trusted interactive development, start a shell in a disposable network namespace with `unshare -Urnm bash`, then run the following commands inside it. Use a background process so the client shares its network namespace. This shell and the local ReBot rollout script give local policies host filesystem access. Use isolated Harbor tasks for untrusted agents.

```sh
mount -t sysfs sysfs /sys
ip link set lo up
export RIG_ADMIN_TOKEN=$(openssl rand -hex 32)
export RIG_CONTROL_DIR=$(mktemp -d)
python -m mrrobo.rigd serve --create-vcan --backend fake --task touch --log runs/rigd &
pid=$!
sh mrrobo/harbor/rig/touch.sh
python -m mrrobo.rigd collect --out build/collected
cat build/collected/result.json
kill "$pid"
wait "$pid"
rmdir "$RIG_CONTROL_DIR"
```

Use `--limit SECONDS` for a simulated time budget. Harbor separately controls wall time. Without `--outputs` the server still records all three MJPEG streams.

## Harbor

Use Linux, Python 3.12, Harbor 0.30.0 and Compose with support for service network namespaces. Use the same Compose implementation to check and deploy tasks. The CPU oracle has been exercised with rootless Podman.

```sh
uv pip install -e '.[verification,rebot]'
python -m mrrobo.harbor.agentic_tasks rig-fake build/rig/touch --cpu-only
scripts/rigd-trial.sh build/rig/touch -e podman -a oracle --cpus ignore --memory ignore --override-gpus 0 -o runs/jobs
```

Regenerate older tasks and rebuild their images. The wrapper checks task sources against the installed generators and pins one fresh local trial with a forced build, cleanup, no retries or automatic mounts, and zero guest GPUs. It accepts Docker or Podman, agent and model selection, agent settings, CPU and memory options, timeout multiplier, job naming, output and verbosity. It rejects task, artifact and Compose overrides. Treat all launcher settings as trusted. An installed guest agent can see its own settings, including values supplied with `--ae`. Keep secrets out of them.

At runtime the agent container works offline. The SDK image includes `tmux` and `asciinema` so Terminus 2 can start its terminal and recording without downloading packages. For simulation a [bus helper](../mrrobo/rigd/bus.py) creates the virtual CAN interfaces and the read-only TCP status listener in the guest network namespace. It sends the three bound sockets once through a private volume mounted only by the helper and Rigd. The simulator has its own offline network namespace. For hardware the host attaches only the assigned virtual peers. Use a controller that works offline, provision model assets ahead of time and keep any external model client in a trusted process outside the agent container.

The CPU smoke image has Python and no video devices. Omit `--cpu-only` to build the SDK image. Full tasks install MotorBridge, rebot_control, LeRobot with reBot support, robstride_dynamics, python-can, can-utils, v4l-utils, OpenCV, ffmpeg and the complete Seeed arm SDK. Simulated tasks retain `/workspace/AGENTS.md`. The SDK image needs network access during build and a working UID/GID mapping for apt on rootless hosts.

The generator accepts `touch`, `lift`, `block_in_bin` and `block_on_plate`. These are simplified tabletop tasks with their own detectors. The touch detector latches a visit within 3 cm of the red marker. Lift checks block height at the end. Bin and plate check the final location and release. The fake touch task ships an oracle. The [ReBot DROID generator](rebot.md) separately creates 29 `rig-sim` tasks with scripted device policies and matching Inspect Robots scenes.

#### Seeed B601-RS SDK compatibility

The full agent image exports [Seeed's pinned SDK](https://github.com/Seeed-Projects/reBotArm_control_py/tree/8e185f1225c3e7f2f95a74673aec2a4875088ad0)
to `/opt/rebot`, including `example/`, `config/`, `urdf/` and the Python sources.
Use `/opt/seeed/bin/python` for the SDK's supported Python 3.11 environment.
The default Python 3.12 used by LeRobot can also import the package, though
Seeed excludes 3.12 from its declared range. The build checks imports and
loads the RS configuration with both interpreters without connecting to CAN.

**Stock motion examples are incompatible with guarded physical runs.** The
following findings come from offline checks with mock feedback and source review.
They do not establish live CAN timing or hardware compatibility.

| Component | Guarded physical behavior |
|---|---|
| Seeed `RebotArm` | Connection requests active reports (type 24). Rigd rejects these requests. Incoming status reports are distinct. Without fresh temperature samples, Seeed refuses to enable. Group disable can issue a bus-wide disable. Disconnect does not verify full-arm rest first. |
| MotorBridge 0.6.1 | RS06 and RS00 scaling agrees with Rigd. Mode reads, mechanical position reads and MIT selection are allowed. Mode verification may issue a disable before retrying. During physical trials Rigd forwards enable requests without checking rest or fresh MIT confirmation. Re-zeroing, non-MIT modes and fault clearing are blocked. |
| Seeed thermal return and `rebot_control` shutdown | Both can target zero on J2 and J3. Agent disable requests during SDK cleanup are rejected unless the entire affected arm is at rest. |
| LeRobot B601 follower | Calibration can request zeroing, and disconnect can request fault clearing. Neither passes the guard. MIT selection alone does not make that lifecycle compatible. |
| `robstride_dynamics` | The pinned sample uses different velocity and torque scales from Rigd for both motor types. Do not assume its MIT frames encode the requested physical values. |

[Offline tests](../tests/test_seeed_sdk.py) exercise both buses and the guarded
startup and shutdown paths. The controller-specific tests run when their
pinned Python packages are importable. They replace the hardware transport.

### Cameras

#### Rootless simulation

For Isaac hosts without loopback devices, generate tasks with MJPEG streams.

```sh
python -m mrrobo.rebot build/rebot-pipes --rig --mjpeg-devices --task yellow_block_on_red_block
# Inside the agent container, capture one overhead image.
ffmpeg -f mjpeg -probesize 32 -analyzeduration 0 -i /dev/video0 -frames:v 1 -c:v copy top.jpg
```

The rig writes a per-trial volume mounted read-only by the agent. Its entrypoint links `/dev/video0`, `/dev/video2` and `/dev/video4` to `/cameras/video0`, `/cameras/video2` and `/cameras/video4` for top, left and right respectively. Each named pipe supports one sequential MJPEG reader at a time. Use FFmpeg's MJPEG demuxer. For multiple readers or single snapshots, open `/cameras/top.jpg`, `left.jpg` or `right.jpg` afresh each time. Readers may skip frames when slow. Capture rate follows the renderer. No host camera pool or module loading is needed.

For a standalone server pass `--camera-dir NEW_DIRECTORY --mjpeg-devices` to `serve --backend sim`. The pipes live in that directory for the episode. To expose them in a private agent namespace mount the directory at `/cameras` and create the three links inside that namespace. Keep the host's /dev unchanged. For V4L2 ioctls or camera controls use native loopback devices.

#### Native V4L2

In the `mrrobo` UI, confirming a physical Rigd trial automatically loads
`v4l2loopback` after sudo authorization on a fresh boot. Install the module
for your running kernel first. The UI prefers video12, video14 and video16,
skipping occupied numbers. It reuses existing virtual cameras and never
unloads a running driver. Physical Inspect uses the mapped webcams directly.

For manual launches or multiple concurrent trials, provision three
exclusive-caps devices per trial. With unused numbers, one example is

```sh
sudo modprobe v4l2loopback devices=3 video_nr=12,14,16 exclusive_caps=1,1,1 card_label="C270 HD WEBCAM,C270 HD WEBCAM,C270 HD WEBCAM"
export RIG_CAMERA_POOL=/dev/video12,/dev/video14,/dev/video16
```

If exactly three virtual video nodes exist, MrRobo can discover them in
numeric order without `RIG_CAMERA_POOL`. An explicit pool takes precedence.
The UI can recreate a single explicit numeric triple after reboot.
Custom paths, multiple triples and partially populated running drivers
require manual provisioning.

The wrapper checks the Linux video device major and leases one triple per process using locks keyed by device numbers. All simultaneous operators must use the same trusted lock directory (`/run/lock/rigd` or a pre-provisioned `RIG_CAMERA_LOCK_DIR`) and exclusive devices. Install `v4l2-ctl` on the host for the preflight driver check. Clear stale video frames between trials. Separate additional triples with spaces. Run one wrapper invocation per task. Rigd requests MJPEG 1280×720 at 30 Hz, keep_format, sustain_framerate and a 1 s timeout. Confirm that the installed driver supports MJPG and that the timeout produces a black frame. Verify negotiated mode and control behavior with v4l2-ctl, OpenCV, LeRobot and ffmpeg before trials. Host devices map to video0, video2 and video4 in top, left and right order. Set `RIG_ID_0`, `RIG_PATH_0` and the corresponding 2 and 4 variables to the measured symlink basenames. Defaults are synthetic. Exposure and white balance are fixed. No metadata or audio nodes are provided.

The wrapper records the trial ID in a lease file for each video device before launch. It releases the leases only after the engine confirms removal of all containers labelled `mrrobo.trial` with that ID. Interruptions or a failed cleanup leave markers. Before clearing a marker, the operator must confirm that the matching containers and camera users are gone and the devices are safe to reassign. Never remove a lock file while a launcher has it open.

### Isaac

Set `OFFLINE_AGENT` to the Harbor name of a preinstalled offline controller. Build the [offline simulator image](../README.md#harbor-tasks) with Isaac Sim 6.2 and tag it `mrrobo-worker:0.1.0`. Use a GPU available through CDI. Generate the task after updating the layout and pinning the intended scene settings.

```sh
python -m mrrobo.harbor.agentic_tasks rig-sim build/rig/bin --task block_in_bin
scripts/rigd-trial.sh build/rig/bin -e podman -a "${OFFLINE_AGENT:?}" --override-gpus 0 -o runs/jobs
```

Set `MRROBO_GPU` on the host. The rig imports the [Seeed RS URDF](https://github.com/Seeed-Projects/reBotArm_control_py/tree/8e185f1225c3e7f2f95a74673aec2a4875088ad0/urdf/RS) to USD. A separate process runs 240 Hz physics and three render products. An initial support keeps idle arms in place until their six axes have been enabled. The gripper maps one motor radian to 50 mm of travel on each prismatic finger. These assumptions need calibration. When graphics falls behind, the simulator preserves physics ticks and skips camera slots. Expect stale feedback during rendering. The tested GPU did not deliver 30 distinct frames per second.

### Real rig

The physical Rigd UI can run as the desktop user on Ubuntu with Docker,
Compose and Buildx installed. It asks sudo to authorize the Docker client
and the virtual CAN namespace operations. Docker access confers root-level
control of the host. Use only trusted projects. The UI and model client
remain under the desktop account. The direct gateway still requires root.

The generator uses a host service so Harbor can stop main before the operator judges. Use a dedicated rootful host, one task and one trial at a time. The physical buses stay in the host namespace. The wrapper identifies main by an unpredictable per-trial label and moves only the vxcan peers into it. The host binds its status service on loopback. A separate offline collector gets read-only access to a temporary directory containing a restricted Unix socket. Main never mounts this directory. The wrapper builds the collector with the host operator’s UID and GID so it can access the private socket and write its own result directory under a rootful engine.

1. Check each motor model, ID, sign, offset, gripper conversion, physical rest support, cable clearance, arm clearance and the path back to rest. Rigd applies the recorded bench offsets in geometry.py and assumes both bases are level. Verify those offsets, including the jaw endpoints, against each physical rig. Do not enable if these assumptions fail. The operator must validate a safe park path and establish measured caps for this installation.
2. Use `scripts/rigd-capture.sh NEW_DIRECTORY` during an attended SDK session for each supported stack. It records both buses and camera settings. Capture scan, enable, MIT, stop and setup reads. Run `python -m mrrobo.rigd.replay NEW_DIRECTORY/trace.candump --buses rebot_l rebot_r` for offline comparison of reply IDs, parameter bytes, delay percentiles and feedback errors. Supply a clean command/reply trace. The comparator assumes ordered replies per motor and excludes UUID equality.
3. Compare tracking and camera alignment for identical scripted motions. Test blocked writes, oversized commands, collisions, disabled motors, loss of feedback, camera loss, silence, thermal escalation and e-stop on an instrumented fixture before any live agent trial. A passing software test does not certify this step.
4. For a custom layout or standalone script launch, make a local copy of `configs/rebot_b601_rs_bimanual.json` and supply measured geometry. Set `calibrated` and `red_team_passed` only after the corresponding work. The supplied file fails closed. Configure `rebot_l` and `rebot_r` up at 1 Mbps, and verify the cameras support the manual controls in cameras.py.
5. For standalone script launches, set `RIG_CALIBRATION` to the local copy, `RIG_ADMIN_TOKEN` to a fresh secret, `RIG_TOP`, `RIG_LEFT`, `RIG_RIGHT` to physical capture paths, and `RIG_CAMERA_POOL` to loopbacks. Set `RIG_OPERATOR_PRESENT=yes` only while attending. `RIG_ENGINE` defaults to docker. Keep credentials on the trusted host. The wrapper sets `RIG_COLLECT_DIR` to a new private directory on each invocation.
6. Generate with `python -m mrrobo.harbor.agentic_tasks rig-real build/rig/physical/uncap-tube --task uncap-tube`. Run through `scripts/rigd-trial.sh`. After the agent stops, inspect private status and supervise recovery as described below. Confirm the rig is off. Then run `python -m mrrobo.rigd judge --success yes` or `--success no` locally as the Rigd user with the same operator settings. The collector polls for up to five minutes.

The separate `rig-direct` variant bypasses the guarded motion controller. It has no Rigd motor process. Its host judge accepts one authenticated judgment. Direct trials additionally require physical by-path camera links, confirmed kernel gateway filter behavior against traces, and `RIG_DIRECT_APPROVED=verified-allowlist-and-physical-estop`. The [identifier mask check](rigd-can.md#direct-gateway) covers the configured forward filter for types 0, 1, 3 and 4. The gateway leaves motor payloads unscreened. The host records candump. Removing both dedicated `rigvx0` and `rigvx1` links cuts forwarding without flushing unrelated gateway rules. This cannot hold a powered arm or replace a physical e-stop. Confirm the agent has stopped and forwarding from its namespace is inactive before judging. The development host rejected gateway rules, so this path is unvalidated.

### Operator terminal

Run `mrrobo` from an editable checkout. The first launch creates four editable
tasks in `build/rig/physical` from visible outcomes in vr-leader-bench recordings.
These cover lifting and uncapping a green-capped tube, removing an orange
bottle cap and placing it back on the bottle. The last task only requires
the cap to stay in place. Set `MRROBO_TASK` to choose a startup task.

Use `mrrobo --graphics` to open the console in Kitty for inline color photos.
The launcher looks for Kitty on PATH or in `~/.local/opt/mrrobo-kitty/usr/bin`.
In a regular GNOME Terminal, `mrrobo` uses color blocks.

Press **D** from review to check the physical bench. This uses the physical
Inspect device assignments below, including any overrides, regardless of
which backend is selected. Before the first save, the guarded Rigd hardware
launcher defaults to `rebot_l` and `rebot_r` with explicit camera paths.

- **M** opens the device mapping editor between trials. Use ↑/↓ to select a
  camera or arm and ←/→ to cycle connected devices. Selecting an occupied
  device swaps the two roles. The highlighted camera has a live preview.
  **Esc** discards edits. With both arms disabled, press **Ctrl+S**, verify
  all five assignments against the bench and press **Y** to save.
- The saved mapping applies to both physical console backends for this OS
  user. It lives in `~/.config/mrrobo/devices.json` (or under `XDG_CONFIG_HOME`).
  It uses camera IDs when available, plus CAN interface names and USB paths.
  Check cables after reconnecting. If a CAN adapter changes ports, verify
  and save the assignments again. Saving does not rename devices, change
  bus state or enable motors. Explicit shell overrides take precedence on
  the next launch. A save replaces them for the current session.

- **R** takes another sample. The three cameras capture concurrently using
  FFmpeg with a 1280×720 MJPEG request at 30 fps. After warm-up, the screen
  shows color snapshots and flags identical or low-contrast frames.
  Press **1**, **2** or **3** to enlarge a view and **0** to show all three.
  Frames stay in memory. Check each view against the physical placement.
- **U** lists the configured physical CAN interfaces that are down. Press
  **Y** to request 1 Mbps and bring them up, or **Esc** to cancel. If needed,
  sudo prompts in the terminal. MrRobo rechecks adapter identity, leaves
  active links alone and refreshes the results. This is a per-boot action.
  It sends no motor commands and does not change startup configuration.
- An active 1 Mbps interface gets a one-second passive check for RobStride
  status frames from IDs 1–7. Silent motors can be connected. Missing IDs
  or no traffic leave wiring unverified. Check the arm assignment separately.
- **P** inside diagnostics runs one active connectivity check. It sends a
  guarded mode-register read (0x7005) to each motor ID 1–7 on each eligible
  adapter. The screen reports reply counts and any missing IDs. Each read
  waits up to 50 ms. This sends no enable, write or motion frames. A full
  response confirms communication only. It cannot establish arm identity,
  calibration or mechanical readiness. During a physical trial **P** parks.
  Press **Esc** to return to review. Diagnostics are unavailable during trials.

Press **B** before launch to choose a backend and **T** to browse its tasks.
Use ↑/↓ and Enter to review a selection, or Esc to cancel. The console remembers
the last task for each backend during the session. Enter starts a simulation.
On hardware, Enter opens a confirmation for one trial. Press **Y** to
confirm attendance and start, or **Esc** to cancel. During a trial the backend is locked.

Both physical console backends use the built-in B601-RS layout when
`RIG_CALIBRATION` is unset. The prompt shows the assumed base positions,
and motor rest positions. The physical preset uses zero on all seven drives per arm.
Simulation retains its own table and rest pose. Physical trials have **no
collision detection or fixed XYZ workspace limits**. The operator must
keep both arms, the table, cables and people clear throughout motion.
Cancel if they do not match the bench or if safety tests are incomplete.
The guard still checks live feedback before enabling. Never force an arm
to match the preset. To supply a different layout, set `RIG_CALIBRATION`
to the approved file. An invalid override blocks launch.

**Y authorizes motion before the agent starts.** With the arms supported and
jaws clear, the console waits for all three cameras and fresh position and
mode readings from all 14 drives. It checks for stationary readings over
100 ms. The pre-task park only corrects drives more than 0.05 rad from
rest. Drives requiring correction must start within their configured motor
limits. Check the full path
including gripper closure before confirming. Targets advance by at most
0.002 rad per 5 ms tick before wire rounding. J2 and J3 retain the 0.02 rad
powered minimum. The preset recognizes closed-jaw readings down to −0.1 rad
without commanding a negative target. After a correction, the controller
waits for disable acknowledgments and another stable rest check before agent
access. Esc or Space cancels the pre-task park and keeps the agent locked.
A failed or incomplete park blocks launch. Do not rely on software hold for
physical support.

The console supplies attendance to the child process for the confirmed trial
and generates a private control token automatically. No shell setup for
attendance or authentication is required. Reset requires another confirmation.

| Backend | Tasks | Execution |
|---|---|---|
| Rigd · Physical hardware | Guarded tasks under `build/rig/physical` | Private operator controls and manual grading |
| Rigd · Isaac simulation | Four generated tasks in `build/rig/sim` plus other generated `rig-sim` tasks | Rigd launcher, simulated CAN, automatic grading |
| Inspect Robots · Isaac simulation | 19 bundled Franka tasks in `harbor/droid` | Podman, trusted MrRobo policy adapter and automatic grading |
| Inspect Robots · Physical ReBot | Shared physical catalog in `build/rig/physical` | CPU Inspect container, guarded CAN and operator grading |

Both simulations require an Isaac worker and `MRROBO_GPU`. Rigd generates
its four tasks on first selection with MJPEG pipes. It uses Docker by default
or the engine named by `RIG_ENGINE`. Inspect uses the [offline worker](../README.md#harbor-tasks)
and the selected model profile. Without a profile, Inspect uses the policy proxy
at `MRROBO_BASE_URL` (default `http://127.0.0.1:8400/v1`). It ignores Rigd agent flags. The host adapter displays assistant text and tool
calls after each completion. Press R after a simulation exits to return to
review. Hardware commands are unavailable in simulation.

#### Inspect Robots on the physical ReBot

Run `mrrobo`, press **B**, select **Inspect Robots · Physical ReBot**, then
press **T** to choose a task. Selecting a task opens review. Enter from review
opens the attendance prompt. Opening a DROID task directly selects simulation.

This mode uses Docker Compose and the simulation policy socket protocol.
The first launch builds a CPU worker image. The console requests sudo for
Docker when running under a regular desktop account. The model bridge stays
on the host. Check the selected model destination before launch. It receives
the task instruction, live images and measured poses.

Each episode has two network-disabled containers with all capabilities
dropped. The main client sees only a read-only policy volume. The trusted
Inspect worker also gets a read-only per-trial directory with the scene,
layout, current camera frames and a Unix socket for joint targets and
feedback. Rigd owns the cameras, physical buses, grade and recovery controls.
The socket permits commands even on a read-only mount. Only the trusted
worker gets this mount. The separate physical Compose deployment is outside
the generated Harbor confinement proofs.
Run `scripts/inspect-physical-smoke.sh` to build and exercise a synthetic
episode with no attached cameras, CAN access or provider calls.

Complete the [bench validation](#real-rig) before use. Confirm the physical stop,
supported rest pose, motor offsets and clearances. Stage the objects manually.
Verify these assignments after reconnecting hardware.

| Input | Bench default | Override |
|---|---|---|
| Left and right PCAN at 1 Mbps | `can1`, `can0` | `RIG_CAN_LEFT`, `RIG_CAN_RIGHT` |
| Overview, left and right C270 | `36286F90`, `EAD76F90`, `82E56F90` | `RIG_TOP`, `RIG_LEFT`, `RIG_RIGHT` as capture paths |

Rigd acquires the physical trial lock and uses the capture devices directly.
The default paths use serial numbers under `/dev/v4l/by-id`. No loopback
cameras or Isaac GPU are needed for physical Inspect.
The worker exchanges targets and feedback through a private socket. Rigd
applies the motor limits and watchdog. A worker exit or
ten-minute trial limit ends policy control. Supervise recovery with the keys
below. Use **Y** or **N** to queue a grade while holding or grade after disable. There is no automated reset.
Inspect logs and the public transcript are under `runs/console`. The final
grade and hardware recordings are in `RIG_LOG` (default `runs/rigd`).

#### Physical task controls

Both physical backends share one editable catalog. Both simulation pickers
are read-only. Press **T** then **A** to add a physical task.
Enter a unique directory name (letters, digits,
underscores and hyphens), press Enter, then write the instructions. Press
**E** on a highlighted task to edit its instructions in place. Ctrl+U clears
the active field. Enter inserts a newline in the instructions. Ctrl+S saves
and opens review. Esc discards the draft. The editor changes only the task text.
Physical Inspect receives that task text alone.

Physical Rigd review shows the full [version 1.1 prompt](../mrrobo/harbor/rig/physical-v1.1.txt)
with the task and container channels `can0` and `can1` filled in. The version
is stored in task metadata. Native runs send this one user message and
save a copy as `prompt-v1.1.txt` in the agent logs. No separate device guide
is installed. Provider system instructions and tool definitions still apply.
Selecting Terminus 2 explicitly adds its terminal protocol as shown in review.

Both backends use operator grading.

#### Rigd agent selection

In physical and simulated Rigd review, **H** switches between the native
coding agent (default) and Terminus 2. The selection persists in
`$XDG_CONFIG_HOME/mrrobo/harness` (normally `~/.config/mrrobo/harness`).
**M** selects the model. Check the resolved client in the title before starting.
An explicit `-a` overrides the saved choice for that invocation.

| Profile | Native client on the host |
|---|---|
| ChatGPT (including Astra) or OpenAI API | Codex (`codex`) |
| Anthropic API | Claude Code (`claude`) |
| Google subscription | Antigravity (`agy`) |
| Gemini API | Gemini CLI (`gemini`) |

Install the selected client before starting. OpenRouter and custom endpoints
require an explicit switch to Terminus 2. There is no automatic fallback.
Inspect Robots continues to use its policy adapter.

The native client gets the robot guide and task together. Its rig MCP server
offers a fresh shell per command in the offline container at `/workspace`
and an image viewer for saved PNG/JPEG files. Files persist between commands.
The agent runs on the trusted host. Provider credentials stay outside the
robot container. Requested images and command results can reach the provider.
The activity tab shows tool calls, text output and the final response.

#### Model profiles

From review press **M** on any backend. Use ↑/↓ to highlight a profile.
**L** opens the provider's sign-in flow. **T** sends two small requests
using a text prompt and a generated color square. It checks the model's
answer and tool call. Tests consume quota and never capture bench images.
**Enter** selects and saves the profile, then returns to review. Starting
a trial takes a separate Enter press. **Esc** returns without selecting.

- **Gemini** uses [Google Antigravity CLI](https://antigravity.google/docs/ide/extensions/acp/)
  (`agy`, tested with 1.6.4). Sign in through **L** with your personal Google
  account. MrRobo isolates this login under `~/.local/share/mrrobo/antigravity`.
  It uses the official client with strict permissions and declines requests for
  local actions. Google controls plan eligibility, available models and usage
  limits. There is no automatic switch to Cloud or API credentials.
- **ChatGPT** uses the [Codex CLI](https://developers.openai.com/codex/auth/)
  with ChatGPT login. Press **E**, then **Ctrl+B** to pick a model or cycle
  through models with **←/→**. Move to **Reasoning** and **Speed** with **↓**
  and use **←/→** to choose a value. **Ctrl+S** saves the profile for both
  Rigd and Inspect Robots. Available settings come from the local Codex
  catalog. Choose a listed model to see Fast or Ultrafast where supported.
  Higher speeds may consume more quota. Changing models resets incompatible
  settings to Default. Default leaves that option to Codex. The adapter runs an
  ephemeral read-only client with shell, plugins, hooks and web search disabled.
- **A** adds a named profile. Choose OpenAI, Anthropic, Gemini or OpenRouter
  for API access. Claude subscriptions cannot be used for this integration
  under [Anthropic's authentication rules](https://code.claude.com/docs/en/legal-and-compliance).
  Local/custom accepts a Chat Completions base URL ending in e.g. `/v1`.
  Use HTTPS for remote hosts. Loopback HTTP is allowed.
- **E** edits the highlighted profile. **Ctrl+B** lists models when supported.
  Type a model ID directly or leave it blank for an account client's default.
  **Ctrl+U** clears a field. **Ctrl+S** saves and selects.
  **D** deletes a saved profile after confirmation. This leaves CLI logins intact.
- **0** restores the original proxy and Harbor defaults. **I** on Rigd
  enters a Harbor model ID for the session. An explicit `-m` or `MODEL`
  at startup takes precedence over a saved profile.

Profiles are stored in `~/.config/mrrobo/models.json` or under `XDG_CONFIG_HOME`.
Masked API keys use the Linux Secret Service through system Python and
PyGObject with the Secret typelib. A blank key keeps an existing key or
uses `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or
`OPENROUTER_API_KEY` for the matching provider. A new custom endpoint
can run without a key.

For Terminus 2 and Inspect only, a host bridge sends the terminal conversation or Inspect's
public task, observations, images and tool history to the selected client.
Account clients apply their own instructions and may retain local history.
Each account turn starts a fresh client with the conversation and translates
Inspect tool choices back into the worker's existing interface. This can
increase latency and quota usage. The bridge and provider clients run
outside the Harbor confinement proof. Verify the destination and test in
simulation before physical use.

For an explicit task and model with Harbor 0.30.0 in the same environment, run

```sh
mrrobo ui build/rig/physical/lift-tube -m "$MODEL"
```

For `rig-real`, the console uses the same launcher, hardware checks and camera leases as
`scripts/rigd-trial.sh`. Run in a Linux terminal that
passes Ctrl+K and Ctrl+Q through to the application. Check both on a disconnected
fixture. Keep the independent physical stop accessible.

Before launch, scroll with arrows, Page Up/Down, Home and End. The review shows
the instruction, agent settings, camera variables, workspace files and image
recipe. Terminus 2 puts its instructions in the first user message. The terminal
state is only known at runtime. Other agents may keep their system prompt private.
Environment values supplied via `--ae` are hidden. Keep secrets out of agent arguments.

| Key | Action |
|---|---|
| Enter | Start a simulation or review the physical layout and attendance prompt. Y authorizes pre-task parking and the physical trial. |
| Space | End agent control and hold enabled drives on both buses. Also interrupts release or parking. |
| P | Check the path to rest before pressing P. If all drives are off, P repeats the pre-task checks and may re-enable joints away from rest. Parking ends with the drives off and agent control locked. |
| Esc | Cancel parking while it is still in progress. Control stays with the operator. |
| Ctrl+K | Request software disable. Support both arms and the load first. |
| G | While holding, open both already-enabled grippers in bounded steps. Check the drop zone first. |
| Y / N | Choose success or failure. During hold or recovery the console queues the latest choice and submits it after confirmed disable. The operator’s choice determines the physical reward, including after a manual stop or safety trip. |
| R | After grading and successful teardown, prepare a new review. Enter is required again. |
| Tab / End | Switch between inputs and activity, or resume following the latest step. |
| Ctrl+Q | Quit the UI and stop the current trial without grading. On hardware this requests immediate motor disable without parking or confirmation. Plain Q has no action. |

A queued grade does not move the arms. Use P to park or support the arms and
press Ctrl+K to disable. Wait for the recorded reward before quitting.
Ctrl+Q discards a queued grade.

**Support both arms and the load before Ctrl+Q. They can drop.** To
park first, press P and wait for the disabled status before quitting.
Quitting during parking interrupts motion and requests disable immediately.
The controller waits up to three seconds for drive acknowledgments. If any
are missing the UI reports unconfirmed disable. Process exit does not establish
that the motors are off.

An unexpected terminal disconnect revokes agent control. An idle controller
exits. If drives may still be powered the controller attempts to hold.
Reopen `mrrobo` as the same user to reach the recovery screen and use
Ctrl+Q with the arms supported. The temporary recovery credential stays
in the private operator socket directory and expires with that controller.

Activity follows the agent's host-side Harbor trajectory. Terminus 2 publishes
a snapshot after each command batch. Agents that only save trajectories on exit
cannot provide live updates. The console keeps recent output on screen. Inspect
`runs/console/<id>/` for the full Harbor job and launcher log. No UI process,
prompt annotation, new mount or telemetry channel is installed in the guest.
The console uses a fresh private control directory for each trial. For separate
local recovery commands, optionally supply a private `RIG_ADMIN_TOKEN` before
opening the console. Use the same token and set `RIG_CONTROL_DIR` to the parent
of the socket shown in the footer. Linux pidfd monitoring requests
a protective hold on console process loss. It cannot detect a frozen display.
A fresh launcher invocation on reset keeps the previous collector and container
separate from the next episode.

## Protocol and evidence

The [MotorBridge protocol implementation](https://github.com/motorbridge/motorbridge/tree/7aabc9851114646a7b2a3c28599e90e6d9802de1/motor_vendors/robstride/src) defines the scaling used here. The [B601 SDK](https://wiki.seeedstudio.com/rebot_arm_b601_rs_mit_control/) identifies IDs 1–3 as RS06 and 4–7 as RS00. Both arms use those IDs. Other SDK tables differ. Verify actual wire values before assuming compatibility. Rigd accepts MIT only, reserves host 0xFC for preflight reads, rejects calibration and persistence changes, and sends a bounded hold for rejected commands to enabled motors.

### Motion protection

The guarded bridge and Inspect ReBot monitor each enabled drive independently. Use raw absolute motor torque in Nm. The first valid sample meeting an instantaneous condition ends the task.

| Joint | Instantaneous | Sustained |
|---|---|---|
| J1–J3 | ≥30.6 | ≥11 continuously for 20 s and sample RMS ≥13 over the window |
| J4–J6 | ≥11.9 | ≥5 continuously for 20 s |
| J7 | >7 | >5 continuously for 3 s |

Disabling a drive, falling outside the qualifying range or losing continuity clears its load history. During physical operation in `running`, a feedback gap over 100 ms no longer trips the guard. Tracking checks can therefore use stale measurements. Startup and recovery still require fresh readings. Invalid readings, motor faults and temperatures above 80 °C for more than five seconds also trip the guard. Simulation still estimates load from applied effort and does not model motor heating. Use `python -m mrrobo.rigd.bench_replay ../vr-leader-bench/logs/*/can.csv` to screen recorded torque before the first motor fault.

Physical rigd accepts MIT targets and finite measured positions outside the [joint intervals](../mrrobo/rigd/geometry.py) on both arms, including the jaws. This applies to autonomous workers as well as teleoperation, including with `--motion-limits`. During physical control, Rigd skips the 0.15 rad tracking check but rejects agent disable requests and MIT commands with Kp below 1 unless the entire affected arm, including the gripper, is at rest. During physical agent control, measured and target positions must be within 0.05 rad of rest (with the calibrated jaw allowance for measurements), speeds below 0.1 rad/s and feedback less than 100 ms old. Startup, automatic parking and operator parking use the same 0.05 rad tolerance. Low-Kp commands during physical agent control also require a position within 0.05 rad of rest and absolute velocity and torque no greater than 0.01 rad/s and 0.01 Nm respectively. Rejection requests a hold at the previous target for an enabled, confirmed motor. Enable requests do not require rest, fresh feedback or recent MIT confirmation. These changes also apply with `--motion-limits`. Startup checks and automatic parking are unchanged. The bridge keeps calibrated parking and release destinations. Simulation retains its joint limits. Physical trials apply no table, arm collision or Cartesian workspace checks. Inspect uses the full chain length for finite action metadata and inverse kinematics for reachability. The optional `--motion-limits` flag adds rate, velocity, feed-forward and gain caps and a command watchdog.

During physical agent control, a disabled drive has 10 ms after an enable request to report mode 2. Mode 0 replies can arrive from earlier setup requests during that interval. Rigd drops agent MIT commands for that drive until confirmation. Repeated enables do not extend the deadline. Missing or late confirmation triggers a protective hold, as does a return to mode 0 after confirmation. Fault checks remain active throughout.

A trip revokes both agent buses and retains the first reason privately. In guarded real trials the host watcher polls the private operator socket every 100 ms and requests that the container engine stop the matching trial agent. The watcher also signals the host native client to exit so Harbor can collect the operator grade even while a model response is pending. CAN lockout is synchronous and independent of the watcher. Physical recovery is separate from task termination. The bridge attempts to hold measured positions with zero feed-forward. A hold can still heat a drive or lose a load. Stay present with an independent physical emergency stop. No trip, disconnect or end request initiates parking.

1. Read `python -m mrrobo.rigd safety` locally. The operator response includes `task_ended`, `phase`, `termination` and recent events. During recovery the result can still be pending.
2. Only authorize `python -m mrrobo.rigd park` with healthy feedback and a verified clear path. The operator request may be refused. A further fault interrupts parking.
3. If parking is unsafe, support the arms and use the physical emergency stop. The private software `estop` command sends disable requests without parking. It cannot cut power or guarantee the motors stopped. Never issue it with an unsupported load.
4. The bridge waits for disabled status from all drives after sending stop requests. Lost power or missing feedback can leave it in `confirming`. Keep the rig isolated for operator inspection. Reset requires completed recovery, grading and an explicit local request. All trips remain in the safety log regardless of the grade.

### Control access

| Listener | Authorized requests | Access |
|---|---|---|
| TCP, default `127.0.0.1:7400` | `GET /health` | Readiness only. This listener has no episode or administration queue. |
| Operator, `$RIG_CONTROL_DIR/control.sock` | `GET /safety`, `POST /end`, `GET /result`, `GET /log`, `POST /reset`, `POST /hold`, `POST /cancel`, `POST /release`, `POST /park`, `POST /estop`, `POST /judge` | Local CLI and the trusted simulation collector. Every request requires `RIG_ADMIN_TOKEN`. |
| Hardware collector, `$RIG_COLLECT_DIR/collect.sock` | `POST /end`, `GET /result` | Available only on hardware when the wrapper provides the directory. Possession of this socket authorizes these two operations. |

Only `health` accepts `--url`. For control commands, set `RIG_CONTROL_DIR` in the server and CLI environments or use the default `~/.cache/mrrobo/rigd`. Choose a short private path for each concurrent server. Use mode 0700 for the private directories. Rigd creates mode 0600 [Linux pathname sockets](https://man7.org/linux/man-pages/man7/unix.7.html). It refuses occupied socket paths. If a process dies abruptly, use a fresh directory. Keep these directories, their parents, the token and the host logs under trusted control.

Episode end is idempotent. A result stays pending until grading and a log requires a closed episode. Reset requires a completed result and a seed. Direct mode implements end, result and judge only. The bearer token grants no rights over TCP or on the collector socket.

Run `python -m verification.rigd_access` with `z3-solver` installed to check the runtime dispatch table against the contract above. The proof ranges over every parsed method, target, listener, command and authentication outcome, including a valid token on TCP. It relies on correct listener binding, socket and mount isolation, trusted HTTP parsing and ordinary Python dictionary semantics. The CPU tests exercise that wiring with local sockets and a simulated episode. Neither the routing proof nor those tests establish physical safety, availability or correctness of the kernel, Python runtime or container engine.

### Evidence

The host's `RIG_LOG` directory defaults to `runs/rigd`. For simulation the wrapper creates a private subdirectory for each trial and mounts only that subdirectory into the rig. Ensure the rig container user has write permission there under the engine's UID mapping. Each episode has a fresh ID. The raw candump stages are in, tx, rx and out for agent input, filtered command, motor response and agent output. MCAP stores decoded JSON per motor. The three MJPEG files contain the submitted bytes. Episode JSONL includes camera offsets, safety events, Harbor version and duration. Set `RIG_HMAC_KEY` for signed results.

Harbor 0.30 treats a separate verifier image as already containing its tests. The generated tests/Dockerfile therefore bundles test.sh in a small Python image. Harbor normally requests a stop of main before running the collect hook in rig. That stop is best effort and may be skipped in error recovery. The API policy enforces the same access limits while main is still running. The verifier reads the result from `/rig-export`, checks the expected task and backend, episode ID, finite duration and integer binary reward, and writes `reward.json`. For simulation it also matches the episode ID, task, backend and seed to the log and requires a closing record with the same duration. Use `python -m mrrobo.rigd audit HOST_RESULT_JSON HARBOR_REWARD_JSON` to read the authoritative host reward and flag disagreement with a nonzero exit code.
