# MrRobo
> "Domo arigato, Mr. Roboto!" - Styx.

MrRobo packages tasks from Isaac Lab-Arena as Harbor tasks, allowing LLMs to perform
robotics tasks using the inspect-robots harness. A wrapper points to the original 
Arena graph, keeps its joint-position controller, and judges success based on Arena's 
episode result. The worker needs Arena with RoboLab and its OpenPI client 
installed.

## Status

Partially implemented: native RoboLab DROID task catalog.

To be implemented: custom tasks (EHSBench).

## Generate and run tasks

Run these commands from the Arena Python environment after installing MrRobo.
Set `ARENA_ROOT` or pass `--arena-root` if Arena is outside the environment.

```sh
mrrobo gen-tasks
mrrobo droid-rollout build/droid-tasks/banana_in_bowl --port 8000 --video
mrrobo gen-tasks --verify --port 8000
```

Start an OpenPI π0.5 DROID policy server before a rollout. The Arena OpenPI server
launcher uses the `pi05_droid_jointpos_polaris` policy configuration and the
`pi05_droid_jointpos` checkpoint. The client defaults to `127.0.0.1:8000`.
The rollout result reports Arena's Boolean success and links to the Arena report.
Verification runs each task on seeds 0 through 9 and exits unsuccessfully if any
requested episode fails. Use `--seeds 42` for a one-seed sweep. Results are written under `build/droid-tasks/_verification`.

The generated task images use `docker/mrrobo-worker.Dockerfile` on an Arena image
with OpenPI client support. Harbor runs can use the task's reference solution or
`mrrobo.harbor.agent:MrroboAgent`. Set `MRROBO_OPENPI_HOST` and
`MRROBO_OPENPI_PORT` to the policy server address reachable from the container.

## RoboLab DROID tasks for the LLM agent

`mrrobo.tasks.droid.generate_agent` writes Arena's native RoboLab DROID catalog as inspect-robots
tasks for the LLM agent (`move_to` over `[x, y, z, yaw, gripper]`). They use Arena's
`droid_abs_ik`: the same DROID robot (Franka Panda + Robotiq 2F-85) and cameras with an absolute
Cartesian IK arm. Each task keeps its own time budget and Arena's success term, and gets 15 tool
calls per object (at most 45).

`mrrobo.embodiments.oracle.OraclePolicy` is the scripted oracle for these tasks (planning in
`mrrobo.embodiments.pick_place`). It acts through the agent's own `move_to` action, one
straight-line move, gripper change or pause per tool call, and stops when the task's tool-call
budget is spent. It reads the scene from the embodiment's privileged observation, so build the
embodiment with `privileged=True`:

```sh
inspect-robots run --task mrrobo -T task_dir=<agent task> -T seeds=0 \
  --policy mrrobo_oracle -P scene=<agent task> --embodiment mrrobo_franka -E scene=<agent task> -E privileged=true
```

### Harbor tasks

`harbor/droid/` holds 19 of these tasks as Harbor tasks. Each was solved by the scripted oracle
in Harbor and run with a Qwen3.5-4B agent in Harbor (seed 0); the base model solves none yet. They
were generated with

```sh
ARENA_ROOT=<Arena checkout> python -c "from pathlib import Path; from mrrobo.tasks.droid import generate_agent; \
  generate_agent(Path('<Arena checkout>'), Path('build/droid-agent-tasks'))"
python -m mrrobo.harbor.droid_tasks build/droid-agent-tasks harbor/droid --rootless-podman \
  --image localhost/mrrobo-worker:latest --names <task> ...
```

Each task's `solution/solve.sh` is the scripted oracle (`mrrobo.harbor.oracle_episode`), so
Harbor's built-in `oracle` agent runs it. Besides the outcome, it writes
`/logs/agent/mrrobo/agent_view.jsonl`: each oracle move as the equivalent agent tool call, with
the tool result and next observation message as the LLM agent's own code renders them. Camera
frames are kept under `/logs/agent/inspect/frames`. The verifier (`tests/test.sh`) scores
`/logs/agent/mrrobo/result.json`: `reward` is Arena's success, plus the partial-reward terms.

To reproduce the oracle run on a rootless Podman host whose GPUs are exposed through CDI (the
tasks' `docker-compose.yaml`; regenerate without `--rootless-podman` for Docker):

```sh
docker build -f docker/mrrobo-worker.Dockerfile --build-arg ARENA_IMAGE=isaaclab_arena:a72262a0f1 \
  -t mrrobo-worker:latest .          # add --build-arg TORCH_CUDA=cu128 on drivers older than 580
export MRROBO_GPU=0 MRROBO_ISAAC_CACHE=$HOME/isaac-cache
mkdir -p $MRROBO_ISAAC_CACHE/{kit,ov,glcache,computecache,ov-data}
harbor run -p harbor/droid -a oracle -e podman --override-gpus 0 --cpus ignore --memory ignore \
  -n 2 -k 1 -o runs/droid-oracle-harbor/jobs --job-name oracle
```

For the LLM agent, use `-a mrrobo.harbor.agent:MrroboAgent` with the policy proxy serving the model
on the host (see `mrrobo.harbor.agent` for its `--ae` settings).
