# Scripted ReBot policies for RoboLab DROID

There are 19 training tasks and 10 evaluation tasks. Both interfaces use the same table, B601-RS pair, task graphs, seeded layouts and Arena success conditions. Each policy takes the task name or scene as input, so these are task-specific baselines. Running an evaluation task with a hand-written detector for that task does not measure zero-shot generalization.

## Setup

Use the Isaac Lab-Arena worker environment with Isaac Sim 6.2, a GPU and access to the RoboLab assets. Install the package in that environment so Inspect Robots discovers both entry points.

```sh
uv pip install -e '.[rebot]'
export ARENA_ROOT=/path/to/IsaacLab-Arena
export REBOT_URDF=/path/to/reBotArm_control_py/urdf/RS/urdf/ReBot_Arm_RS.urdf
python -m mrrobo.rebot build/rebot-tasks --rig
```

Use the [Seeed RS model](https://github.com/Seeed-Projects/reBotArm_control_py/tree/8e185f1225c3e7f2f95a74673aec2a4875088ad0/urdf/RS) with its meshes. The default URDF path in the worker is `/opt/rebot/urdf/RS/urdf/ReBot_Arm_RS.urdf`. An existing fixed-base, zero-drive conversion can be supplied via `REBOT_USD`. The simulator applies convex decomposition to the finger collision meshes to keep the gap between the pads open.

Omit `--rig` to generate only the Inspect scene directories. Repeat `--task NAME` to select a subset. The generator preserves the original train/eval split. Five task graphs live in `mrrobo/tasks/robolab` and reference the same Arena assets as the native catalog.

## Inspect Robots

```sh
scene=build/rebot-tasks/inspect/train/banana_on_plate
inspect-robots run --task mrrobo -T task_dir="$scene" -T seeds=125 \
  --embodiment mrrobo_rebot -E scene="$scene" -E urdf="$REBOT_URDF" -E privileged=true \
  --policy mrrobo_rebot_oracle -P scene="$scene"
```

The oracle extends the original DROID planner. It uses the privileged snapshot for surface grasps, clearance, placement, completion checks and retries. It selects an arm for each transfer and clears the shared drop area on arm changes. For thin objects near the far edge it checks for a clear stroke, draws the object closer with closed pads, then remeasures the grasp. The tool-call and environment-step limits come from the DROID task. Score with Arena's binary success. The Franka partial-credit predicates are specific to its hand.

At 15 Hz an action contains two `[x, y, z, yaw, closed]` targets, left arm first. Positions are pad centres in metres in the common table frame. Yaw specifies the finger closing axis in radians, modulo π. Zero opens the hand and one closes it. To leave an arm still, repeat its last target. The observation contains the corresponding ten state values and three letterboxed 256 × 256 RGB views. The simulator runs 16 physics steps per action.

For an untrusted Inspect agent, use the [isolated Harbor setup](../README.md#harbor-tasks)
and generate with `--rebot`. Include the RS assets at the default path in the
worker image. The privileged oracle runs only when the trusted launcher sets
`MRROBO_ORACLE=1`. The local commands in this guide assume trusted policies.

## Continuous Rigd

The device policy uses the public task name, calibrated overhead RGB, the robot geometry and live motor replies. It has no scene, seed, object poses, depth, task progress or reward input. The client waits up to three seconds for a usable image if the camera starts with black frames.

The policy segments objects by colour, contours and circular features, estimates grasp points at approximate object heights, then checks both arms' reach and link clearance. It spaces large bottles along the bin and adjusts the wrist to keep the fingers level for wide objects at long reach. When a high hover is beyond reach, the planner can move a drop up to 6 cm toward the carrying arm within a large bin. The CAN loop adapts its speed to tracking lag, checks the jaw opening after pickup and compensates for the coffee pot’s weight during transport.

Most tasks use the opening image for the whole sequence. If the bin rim blocks a finger beside the raisin box, the arm nudges the bin away with closed fingertips above the box, then parks for a fresh image and plans the pickup and drop again. Occlusion, tipping or movement during earlier transfers can still invalidate later picks.

The local launcher uses two newly created virtual CAN buses and exports each latest MJPEG frame as an atomic JPEG file. Use a fresh Linux network namespace with `vcan` support, iproute2 and curl. With `pasta` installed, the `--pasta` option creates the namespace and gives each concurrent Isaac worker private shared memory. Network access lets Arena fetch assets.

```sh
scripts/rebot-rollout.sh --pasta \
  build/rebot-tasks/inspect/eval/onion_on_plate 10000 runs/rebot/onion-10000
cat runs/rebot/onion-10000/result.json
```

Use a new output directory for each trial. The server starts the clock after building the scene, before the client acquires its image. It keeps stepping independently of the client. The launcher saves the client transcript, recorded streams, episode log and server result. A completed script is not proof of placement. Use `reward` in `result.json` to check success.

To inspect a route without opening CAN, point the client at a directory containing a starting frame named `top.jpg`.

```sh
python -m mrrobo.rebot.rigd_policy onion_on_plate --preview --camera-dir /path/to/frames
```

For [Harbor](rigd.md#harbor), use the corresponding directory under `build/rebot-tasks/rig-sim` with `scripts/rigd-trial.sh` and the oracle agent. By default the reference solution uses `/dev/video0` on a host with three loopback devices. Add `--mjpeg-devices` to `--rig` at generation time for rootless [MJPEG pipes](rigd.md#cameras) and JPEG snapshots. The reference policy then reads the overhead snapshot. Only the rig service gets the scene and simulator. Both modes use virtual `can0` and `can1` and refuse hardware buses.

The local rollout script also publishes the three MJPEG pipes in the output cameras directory during the episode. To additionally write native loopback devices, set `RIG_VIDEO_OUTPUTS=/dev/video12,/dev/video14,/dev/video16` to three available host loopback nodes in top, left, right order.

The DROID simulator solves finger impedance implicitly at 240 Hz using the RS finger mass, slide armature and 50 mm/rad travel. A high damping gain during a hold can otherwise reverse a slide's motion in one explicit step and inject energy into a nearby object. The independent finger forces still share the motor torque limit.

## Wall-clock calibration

The last JSON line of a completed policy log reports client wall time in `seconds` and its triple in `three_times_seconds`. For calibration, record successful runs on the intended worker and choose representative scripted times. The generator accepts a JSON object mapping each selected task name to its **unmultiplied** time in seconds. For example, given `{"onion_on_plate": 20.0}` in `times.json`, this sets a 60-second server budget.

```sh
python -m mrrobo.rebot build/calibrated --rig --task onion_on_plate --runtimes times.json
```

For a local run, set `REBOT_WALL_LIMIT` to the final budget in seconds. The equivalent server option is `--wall-limit`. Omitting it leaves the simulator running until collection. The separate `--limit` option measures physics time, which can run slower than wall time.

## Simulation fixture

The B601-RS bases face forward at `(0.170, +0.300, 0.003)` m on the left and `(0.170, −0.300, 0.003)` m on the right. This matches the 60 cm centre spacing and 14 cm front inset in EHSBench. A 16.8 cm steel extension continues the RoboLab tabletop toward the operator, supporting both feet at the original surface height. This keeps DROID objects, cameras and task coordinates in place. The parked arms fold back to clear the overhead view.

The frame uses +x forward, +y left and +z up. The overhead camera looks straight down from `(0.545, 0, 1.50)` m, with +x up and +y left in the image. Its focal length is 1400 pixels at 1280 × 720. The RGB detector masks the projected feet. The simulator and the WebXR leader share the [fixture calibration](../mrrobo/rebot/calibration.py), including the fingertip height check and the inter-arm capsule clearances. Hardware layouts and guards retain their existing settings.

For headset and scripted simulation clients, see the [local DROID interface](teleop.md).
