# Rigd

Rigd gives the agent two SocketCAN interfaces and three V4L2 capture nodes. It runs a CPU model, an Isaac Sim 6.2 scene, or a physical CAN bridge behind those interfaces. The agent can use an SDK or send raw CAN frames. The TCP listener exposes read-only status. Episode administration and collection use private filesystem sockets.

**Treat the hardware paths as experimental.** The supplied geometry, camera calibration, joint convention, gains, contact thresholds, firmware version and reply delay are provisional. The real rig has not passed hardware acceptance. In particular, a software hold can fail if the process, bus or motor power fails. A supported arm and an attending operator with an independent physical e-stop plan are necessary. Disabling can drop an arm.

See the [verification scope and deployment assumptions](confinement.md) for the
digital isolation result and the [guarded CAN proof](rigd-can.md) for its wire
contract. Neither one certifies the physical system.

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

At runtime the agent container works offline. For simulation a [bus helper](../mrrobo/rigd/bus.py) creates the virtual CAN interfaces and the read-only TCP status listener in the guest network namespace. It sends the three bound sockets once through a private volume mounted only by the helper and Rigd. The simulator has its own offline network namespace. For hardware the host attaches only the assigned virtual peers. Use a controller that works offline, provision model assets ahead of time and keep any external model client in a trusted process outside the agent container.

The CPU smoke image has Python and no video devices. Omit `--cpu-only` to build the SDK image. Full tasks install MotorBridge, rebot_control, LeRobot with reBot support, robstride_dynamics, python-can, can-utils, v4l-utils, OpenCV, ffmpeg and the RS URDF. Scripts in main can read `/workspace/AGENTS.md`. The SDK image needs network access during build and a working UID/GID mapping for apt on rootless hosts.

The generator accepts `touch`, `lift`, `block_in_bin` and `block_on_plate`. These are simplified tabletop tasks with their own detectors. The touch detector latches a visit within 3 cm of the red marker. Lift checks block height at the end. Bin and plate check the final location and release. The fake touch task ships an oracle. The [ReBot DROID generator](rebot.md) separately creates 29 `rig-sim` tasks with scripted device policies and matching Inspect Robots scenes.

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

Provision three exclusive-caps v4l2loopback devices per concurrent trial on the host. On a fresh host with unused numbers, one example is

```sh
sudo modprobe v4l2loopback devices=3 video_nr=12,14,16 exclusive_caps=1,1,1 card_label="C270 HD WEBCAM,C270 HD WEBCAM,C270 HD WEBCAM"
export RIG_CAMERA_POOL=/dev/video12,/dev/video14,/dev/video16
```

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

The generator uses a host service so Harbor can stop main before the operator judges. Use a dedicated rootful host, one task and one trial at a time. The physical buses stay in the host namespace. The wrapper identifies main by an unpredictable per-trial label and moves only the vxcan peers into it. The host binds its status service on loopback. A separate offline collector gets read-only access to a temporary directory containing a restricted Unix socket. Main never mounts this directory. The collector requires a rootful engine with a matching host UID for the socket.

1. Check each motor model, ID, sign, offset, gripper conversion, physical rest support, cable clearance, workspace and collision radii. Rigd assumes motor radians agree with the URDF and both bases are level. Do not enable if these assumptions fail. The operator must validate a safe park path and establish measured caps for this installation.
2. Use `scripts/rigd-capture.sh NEW_DIRECTORY` during an attended SDK session for each supported stack. It records both buses and camera settings. Capture scan, enable, MIT, stop and setup reads. Run `python -m mrrobo.rigd.replay NEW_DIRECTORY/trace.candump --buses rebot_l rebot_r` for offline comparison of reply IDs, parameter bytes, delay percentiles and feedback errors. Supply a clean command/reply trace. The comparator assumes ordered replies per motor and excludes UUID equality.
3. Compare tracking and camera alignment for identical scripted motions. Test blocked writes, oversized commands, collisions, disabled motors, loss of feedback, camera loss, silence, thermal escalation and e-stop on an instrumented fixture before any live agent trial. A passing software test does not certify this step.
4. Make a local copy of `configs/rebot_b601_rs_bimanual.json` and supply measured geometry. Set `calibrated` and `red_team_passed` only after the corresponding work. The supplied file fails closed. Configure `rebot_l` and `rebot_r` up at 1 Mbps, and verify the cameras support the manual controls in cameras.py.
5. Set `RIG_CALIBRATION` to the local copy, `RIG_ADMIN_TOKEN` to a fresh secret, `RIG_TOP`, `RIG_LEFT`, `RIG_RIGHT` to physical capture paths, and `RIG_CAMERA_POOL` to loopbacks. Set `RIG_OPERATOR_PRESENT=yes` only while attending. `RIG_ENGINE` defaults to docker. Keep credentials on the trusted host. The wrapper sets `RIG_COLLECT_DIR` to a new private directory on each invocation.
6. Generate with `python -m mrrobo.harbor.agentic_tasks rig-real build/rig/real --instruction "Place the block in the bin" --task block_in_bin`. Run through `scripts/rigd-trial.sh`. Confirm that the agent has stopped and the rig has parked after the end request. Then run `python -m mrrobo.rigd judge --success yes` or `--success no` locally as the Rigd user with the same operator settings. The collector polls for up to five minutes.

The separate `rig-direct` variant bypasses the guarded motion controller. It has no Rigd motor process. Its host judge accepts one authenticated judgment. Direct trials additionally require physical by-path camera links, confirmed kernel gateway filter behavior against traces, and `RIG_DIRECT_APPROVED=verified-allowlist-and-physical-estop`. The [identifier mask check](rigd-can.md#direct-gateway) covers the configured forward filter for types 0, 1, 3 and 4. The gateway leaves motor payloads unscreened. The host records candump. Removing both dedicated `rigvx0` and `rigvx1` links cuts forwarding without flushing unrelated gateway rules. This cannot hold a powered arm or replace a physical e-stop. Confirm the agent has stopped and forwarding from its namespace is inactive before judging. The development host rejected gateway rules, so this path is unvalidated.

## Protocol and evidence

The [MotorBridge protocol implementation](https://github.com/motorbridge/motorbridge/tree/7aabc9851114646a7b2a3c28599e90e6d9802de1/motor_vendors/robstride/src) defines the scaling used here. The [B601 SDK](https://wiki.seeedstudio.com/rebot_arm_b601_rs_mit_control/) identifies IDs 1–3 as RS06 and 4–7 as RS00. Both arms use those IDs. Other SDK tables differ. Verify actual wire values before assuming compatibility. Rigd accepts MIT only, reserves host 0xFC for preflight reads, rejects calibration and persistence changes, and sends a bounded hold for rejected commands to enabled motors.

### Motion protection

By default the guarded bridge leaves joint position, velocity, target slew rate, feed-forward torque and gain limits off. It skips table, self and inter-arm collision checks and does not hold on command silence. These defaults apply to fake, simulated and real backends. Pass `--motion-limits` to `rigd serve` to enable those checks and the 100 ms command watchdog together. Physical stops, simulator dynamics and protocol encoding ranges still apply.

In both configurations a single motor can trigger a hold on both arms.

| Feedback | Trigger |
| --- | --- |
| Temperature | The same motor reports above 80 °C for more than 5 seconds. A sample at or below 80 °C resets its timer. |
| Motor fault | Any nonzero status fault bits or nonzero fault report |

The controller locks out the agent, commands enabled motors to hold their measured positions for 100 ms, then attempts a controlled return to rest and disables the motors. This replaces the old 125 °C park and 140 °C disable thresholds. The lockout lasts until the next reset.

These triggers act only while the episode is running or holding. Once parking or an estop has begun, including the automatic parking at the end of a real episode, rigd ignores further faults and temperature readings and continues the return to rest. Nothing escalates to an immediate disable. The attending operator must watch the motors and use the physical stop if a drive faults or overheats while parking.

The absolute torque check (85% of peak on one sample) is disabled with `TORQUE_OVERLOAD` in [safety.py](../mrrobo/rigd/safety.py) on every backend, including real hardware. The fake and sim backends report commanded effort clamped to peak as measured torque, so any high-gain step tripped it. It stays off until a pipeline simulates measured torque.

Workspace, tracking error, limp-mode and rest checks remain active. The separate real feedback watchdog still holds after 100 ms without motor feedback. If a drive replies only to commands, command silence can therefore still cause a feedback timeout. Parking can stall if feedback is missing, the workspace check blocks motion or an arm cannot follow. Escalate to the attending operator.

### Control access

| Listener | Authorized requests | Access |
|---|---|---|
| TCP, default `127.0.0.1:7400` | `GET /health`, `GET /safety` | Readiness, phase and recent intervention metadata only. This listener has no episode or administration queue. |
| Operator, `$RIG_CONTROL_DIR/control.sock` | `POST /end`, `GET /result`, `GET /log`, `POST /reset`, `POST /park`, `POST /estop`, `POST /judge` | Local CLI and the trusted simulation collector. Every request requires `RIG_ADMIN_TOKEN`. |
| Hardware collector, `$RIG_COLLECT_DIR/collect.sock` | `POST /end`, `GET /result` | Available only on hardware when the wrapper provides the directory. Possession of this socket authorizes these two operations. |

The TCP listener receives status snapshots from the episode thread. Only `reason`, `phase`, `bus` and `motor` fields can appear in public safety events. The CLI accepts `--url` for `health` and `safety` only. For control commands, set `RIG_CONTROL_DIR` in the server and CLI environments or use the default `~/.cache/mrrobo/rigd`. Choose a short private path for each concurrent server. Use mode 0700 for the private directories. Rigd creates mode 0600 [Linux pathname sockets](https://man7.org/linux/man-pages/man7/unix.7.html). It refuses occupied socket paths. If a process dies abruptly, use a fresh directory. Keep these directories, their parents, the token and the host logs under trusted control.

Episode end is idempotent. A result stays pending until grading and a log requires a closed episode. Reset requires a completed result and a seed. Direct mode implements end, result and judge only. The bearer token grants no rights over TCP or on the collector socket.

Run `python -m verification.rigd_access` with `z3-solver` installed to check the runtime dispatch table against the contract above. The proof ranges over every parsed method, target, listener, command and authentication outcome, including a valid token on TCP. It relies on correct listener binding, socket and mount isolation, trusted HTTP parsing and ordinary Python dictionary semantics. The CPU tests exercise that wiring with local sockets and a simulated episode. Neither the routing proof nor those tests establish physical safety, availability or correctness of the kernel, Python runtime or container engine.

### Evidence

The host's `RIG_LOG` directory defaults to `runs/rigd`. For simulation the wrapper creates a private subdirectory for each trial and mounts only that subdirectory into the rig. Ensure the rig container user has write permission there under the engine's UID mapping. Each episode has a fresh ID. The raw candump stages are in, tx, rx and out for agent input, filtered command, motor response and agent output. MCAP stores decoded JSON per motor. The three MJPEG files contain the submitted bytes. Episode JSONL includes camera offsets, safety events, Harbor version and duration. Set `RIG_HMAC_KEY` for signed results.

Harbor 0.30 treats a separate verifier image as already containing its tests. The generated tests/Dockerfile therefore bundles test.sh in a small Python image. Harbor normally requests a stop of main before running the collect hook in rig. That stop is best effort and may be skipped in error recovery. The API policy enforces the same access limits while main is still running. The verifier reads the result from `/rig-export`, checks the expected task and backend, episode ID, finite duration and integer binary reward, and writes `reward.json`. For simulation it also matches the episode ID, task, backend and seed to the log and requires a closing record with the same duration. Use `python -m mrrobo.rigd audit HOST_RESULT_JSON HARBOR_REWARD_JSON` to read the authoritative host reward and flag disagreement with a nonzero exit code.
