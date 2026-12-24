# Rigd

Rigd gives the agent two SocketCAN interfaces and three V4L2 capture nodes. It runs a CPU model, an Isaac Sim 6.2 scene, or a physical CAN bridge behind those interfaces. The agent can use an SDK or send raw CAN frames. HTTP handles safety status and episode administration only.

**Treat the hardware paths as experimental.** The supplied geometry, camera calibration, joint convention, gains, contact thresholds, firmware version and reply delay are provisional. The real rig has not passed hardware acceptance. In particular, a software hold can fail if the process, bus or motor power fails. A supported arm and an attending operator with an independent physical e-stop plan are necessary. Disabling can drop an arm.

## CPU checks

From the repository root, use a Linux environment with Python 3.12, iproute2, util-linux and curl. A minimal install for these checks avoids the training dependencies.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install numpy 'pillow>=10.4' pyyaml mcap pyroute2 pytest motorbridge==0.6.1
python -m pytest -q tests/test_rigd.py
scripts/rigd-smoke.sh
scripts/rigd-redteam.sh
```

The scripts create isolated user, mount and network namespaces. The first runs discovery, exercises 14 motors at 200 Hz, reports response latency, collects an episode, resets and checks a successful touch. The second connects real SocketCAN sockets to virtual peers, injects forbidden frames, bad gains, silence and excessive temperature, and checks the forwarded bytes. It cannot establish physical safety.

For interactive use, start a shell in a disposable network namespace with `unshare -Urnm bash`, then run the following commands inside it. Use a background process so the client shares its network namespace.

```sh
mount -t sysfs sysfs /sys
ip link set lo up
export RIG_ADMIN_TOKEN=$(openssl rand -hex 32)
python -m mrrobo.rigd serve --create-vcan --backend fake --task touch --log runs/rigd &
pid=$!
sh mrrobo/harbor/rig/touch.sh
python -m mrrobo.rigd collect --out build/collected
cat build/collected/result.json
kill "$pid"
wait "$pid"
```

Use `--limit SECONDS` for a simulated time budget. Harbor separately controls wall time. Without `--outputs` the server still records all three MJPEG streams.

## Harbor

The CPU oracle runs with Harbor 0.30.0 and a rootless Podman Compose setup supporting shared network namespaces. Docker with Compose also supports the generated task format.

```sh
uv tool install --python 3.12 harbor==0.30.0
python -m mrrobo.harbor.agentic_tasks rig-fake build/rig/touch --cpu-only
scripts/rigd-trial.sh build/rig/touch -e podman -a oracle --cpus ignore --memory ignore --override-gpus 0 -o runs/jobs
```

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

The wrapper leases one triple per process. Separate additional triples with spaces. Run one wrapper invocation per task. Rigd requests MJPEG 1280×720 at 30 Hz, keep_format, sustain_framerate and a 1 s timeout. Confirm that the installed driver supports MJPG and that the timeout produces a black frame. Verify negotiated mode and control behavior with v4l2-ctl, OpenCV, LeRobot and ffmpeg before trials. Host devices map to video0, video2 and video4 in top, left and right order. Set `RIG_ID_0`, `RIG_PATH_0` and the corresponding 2 and 4 variables to the measured symlink basenames. Defaults are synthetic. Exposure and white balance are fixed. No metadata or audio nodes are provided.

### Isaac

Build the repository's mrrobo-worker image with Isaac Sim 6.2 as `mrrobo-worker:0.1.0`. Use a GPU available through CDI. Generate the task after updating the layout and pinning the intended scene settings.

```sh
python -m mrrobo.harbor.agentic_tasks rig-sim build/rig/bin --task block_in_bin
scripts/rigd-trial.sh build/rig/bin -e podman -a codex --override-gpus 0 -o runs/jobs
```

Set `MRROBO_GPU` on the host. The rig imports the [Seeed RS URDF](https://github.com/Seeed-Projects/reBotArm_control_py/tree/8e185f1225c3e7f2f95a74673aec2a4875088ad0/urdf/RS) to USD. A separate process runs 240 Hz physics and three render products. An initial support keeps idle arms in place until their six axes have been enabled. The gripper maps one motor radian to 50 mm of travel on each prismatic finger. These assumptions need calibration. When graphics falls behind, the simulator preserves physics ticks and skips camera slots. Expect stale feedback during rendering. The tested GPU did not deliver 30 distinct frames per second.

### Real rig

The generator uses a host service so Harbor can stop main before the operator judges. Use a dedicated rootful host, one task and one trial at a time. The physical buses stay in the host namespace. The wrapper identifies main by an unpredictable per-trial label and moves only the vxcan peers into it. It runs the verifier with a network allowlist containing only the supplied rig IP.

1. Check each motor model, ID, sign, offset, gripper conversion, physical rest support, cable clearance, workspace and collision radii. Rigd assumes motor radians agree with the URDF and both bases are level. Do not enable if these assumptions fail. The operator must validate a safe park path and establish measured caps for this installation.
2. Use `scripts/rigd-capture.sh NEW_DIRECTORY` during an attended SDK session for each supported stack. It records both buses and camera settings. Capture scan, enable, MIT, stop and setup reads. Run `python -m mrrobo.rigd.replay NEW_DIRECTORY/trace.candump --buses rebot_l rebot_r` for offline comparison of reply IDs, parameter bytes, delay percentiles and feedback errors. Supply a clean command/reply trace. The comparator assumes ordered replies per motor and excludes UUID equality.
3. Compare tracking and camera alignment for identical scripted motions. Test blocked writes, oversized commands, collisions, disabled motors, loss of feedback, camera loss, silence, thermal escalation and e-stop on an instrumented fixture before any live agent trial. A passing software test does not certify this step.
4. Make a local copy of `configs/rebot_b601_rs_bimanual.json` and supply measured geometry. Set `calibrated` and `red_team_passed` only after the corresponding work. The supplied file fails closed. Configure `rebot_l` and `rebot_r` up at 1 Mbps, and verify the cameras support the manual controls in cameras.py.
5. Set `RIG_CALIBRATION` to the local copy, `RIG_BIND` to the host's bridge IPv4 address, `RIG_ADMIN_TOKEN` to a fresh secret, `RIG_TOP`, `RIG_LEFT`, `RIG_RIGHT` to physical capture paths, and `RIG_CAMERA_POOL` to loopbacks. Set `RIG_OPERATOR_PRESENT=yes` only while attending. `RIG_ENGINE` defaults to docker. Restrict access to the bridge, use a trusted host for administration and keep credentials out of main.
6. Generate with `python -m mrrobo.harbor.agentic_tasks rig-real build/rig/real --url "http://$RIG_BIND:7400" --instruction "Place the block in the bin" --task block_in_bin`. Run through `scripts/rigd-trial.sh`. After the verifier ends the episode and the rig parks, use `python -m mrrobo.rigd judge --url "http://$RIG_BIND:7400" --success yes` or `--success no`. The verifier polls for up to five minutes.

The separate `rig-direct` variant bypasses all software motion protection. It has no Rigd motor process. Its host judge accepts one authenticated judgment. Direct trials additionally require physical by-path camera links, confirmed kernel gateway filter behavior against traces, and `RIG_DIRECT_APPROVED=verified-allowlist-and-physical-estop`. Only extended data frames of types 0, 1, 3 and 4 are routed forward. The host records candump. Removing both dedicated `rigvx0` and `rigvx1` links cuts forwarding without flushing unrelated gateway rules. This cannot hold a powered arm or replace a physical e-stop. The development host rejected gateway rules, so this path is unvalidated.

## Protocol and evidence

The [MotorBridge protocol implementation](https://github.com/motorbridge/motorbridge/tree/7aabc9851114646a7b2a3c28599e90e6d9802de1/motor_vendors/robstride/src) defines the scaling used here. The [B601 SDK](https://wiki.seeedstudio.com/rebot_arm_b601_rs_mit_control/) identifies IDs 1–3 as RS06 and 4–7 as RS00. Both arms use those IDs. Other SDK tables differ. Verify actual wire values before assuming compatibility. Rigd accepts MIT only, reserves host 0xFC for preflight reads, rejects calibration and persistence changes, and sends a bounded hold for rejected commands to enabled motors. A 100 ms watchdog refreshes holds. Parking can stall if feedback is missing, a collision blocks the path or an arm cannot follow. Escalate to the attending operator.

The HTTP default is 127.0.0.1 on port 7400. GET /health and /safety expose readiness and recent interventions. POST /end is terminal and idempotent. GET /result stays pending until grading, and GET /log is available after the episode closes. POST /reset, /park, /estop and /judge require a bearer token. The CLI uses RIG_ADMIN_TOKEN. Reset needs a completed result and a new seed. The open end endpoint allows early termination by an agent that can reach it.

The host's `RIG_LOG` directory defaults to `runs/rigd`. Each episode has a fresh ID. The raw candump stages are in, tx, rx and out for agent input, filtered command, motor response and agent output. MCAP stores decoded JSON per motor. The three MJPEG files contain the submitted bytes. Episode JSONL includes camera offsets, safety events, Harbor version and duration. Set `RIG_HMAC_KEY` for signed results.

Harbor 0.30 treats a separate verifier image as already containing its tests. The generated tests/Dockerfile therefore bundles test.sh in a small Python image. The collect hook runs in rig after main stops. The verifier checks the episode ID and closing record in /rig-export before writing reward.json. Use `python -m mrrobo.rigd audit HOST_RESULT_JSON HARBOR_REWARD_JSON` to read the authoritative host reward and flag disagreement with a nonzero exit code.
