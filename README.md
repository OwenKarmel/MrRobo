# MrRobo
> "Domo arigato, Mr. Roboto!" - Styx.

MrRobo packages tasks from Isaac Lab-Arena as Harbor tasks, allowing LLMs to perform
robotics tasks using the inspect-robots harness. A wrapper points to the original 
Arena graph, keeps its joint-position controller, and judges success based on Arena's 
episode result. The worker needs Arena with RoboLab and its OpenPI client 
installed.

## Status

Partially implemented: native RoboLab DROID task catalog, 19 DROID tasks for LLM agents in Harbor,
and SFT + GRPO training of a Qwen3.5-4B agent on them.

To be implemented: custom tasks (EHSBench).

## When to use Harbor

Every LLM-agent episode runs the same code (`mrrobo.train.worker.run_episode`), in one of two ways:

| | Harbor (`harbor run -p harbor/droid ...`) | Direct workers (`mrrobo droid ...`) |
|---|---|---|
| Use for | **headline results**, and anything others should reproduce | training, demonstrations, quick checks |
| Isolation | a fresh container and simulator per trial, scored by the task's verifier | simulators stay open between episodes |
| Speed | slower: every trial starts Isaac Sim | faster |

Quote success rates from Harbor runs, and label numbers from direct workers as such. Compare models on
the same seeds, call budget and camera setting.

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
mkdir -p $MRROBO_ISAAC_CACHE/{kit,ov,glcache,computecache,ov-data,layouts}
harbor run -p harbor/droid -a oracle -e podman --override-gpus 0 --cpus ignore --memory ignore \
  -n 2 -k 1 -o runs/droid-oracle-harbor/jobs --job-name oracle
```

For the LLM agent, serve the model on the host with the policy proxy, then run `MrroboAgent`. Give it
the call budget the model was trained with (the default is the task's own, 15 per object):

```sh
mrrobo proxy <run config> --adapter <adapter dir>      # leave out --adapter for the base model
harbor run -p harbor/droid -a mrrobo.harbor.agent:MrroboAgent -e podman --override-gpus 0 \
  --cpus ignore --memory ignore -n 2 -k 1 -o runs/headline/jobs --job-name <model>-s10000 \
  --ae MRROBO_BASE_URL=http://127.0.0.1:8400/v1 --ae MRROBO_SEED=10000 \
  --ae MRROBO_CALL_BUDGET=50 --ae MRROBO_MIN_ENV_STEPS=2000
```

`MRROBO_BASE_URL` must use the run config's `proxy_port`. One `harbor run` covers one seed; repeat it
with other `MRROBO_SEED` values. `mrrobo.harbor.agent` lists the other settings.

A seed fixes the object layout. Layouts are solved 25 seeds at a time and saved, by default under
`~/.cache/mrrobo/layouts` for direct workers and `$MRROBO_ISAAC_CACHE/layouts` for Harbor. Set
`MRROBO_LAYOUT_CACHE` to one directory for both so they use the same scenes.

### Training

`mrrobo droid demos | sft | rates | plan | grpo <config>` runs the pipeline in
`mrrobo.train.droid_pipeline`: the scripted oracle demonstrates through the agent's own tool calls
(`mrrobo.train.teacher`), SFT warm-starts the model, and GRPO continues from there.

GRPO has used three rewards (`mrrobo.reward`). All give 1 for a success, minus a penalty per malformed
tool call; they differ in what an unsolved attempt earns:

| | `reward.mode` | unsolved attempt | cap | malformed call |
|---|---|---|---|---|
| **reward v0** | `partial`, before the strict grasp check (27bbec8) | grasp 0.1 (the loose check, now "nearby"), lift 0.1, transport 0.2 | 0.4 | -0.05 |
| **reward v1** | `partial` | nearby 0.1, strict grasp 0.05, lift 0.1, transport 0.2 | 0.4 | -0.05 |
| **reward v2** | `closer` | getting closer 0-0.1, nearby 0.05, grasp 0.05, lift 0.1, carrying closer 0-0.1, over the destination 0.1 | 0.5 | -0.02 |

v1 split v0's loose grasp check into "nearby" and a strict grasp, and counts lifts of thin features
such as a rim or stem. v2 adds graded credit: how close the gripper was when it last closed, and how
close the lifted object was to its destination when let go. Results from before v1 load with their
loose grasp as "nearby". The demonstration and SFT configs use `success_tiebreak`, which only labels
episodes; it does not train anything.

## What lives outside the repository

A checkout is not self-contained: training and Harbor runs use the following, found by absolute path.
Moving the project to another directory or account means copying each of them and updating every
place that names its path.

| What | Used by | Where its path is set |
|---|---|---|
| Isaac Lab-Arena checkout (RoboLab tasks, OpenPI client) and its `.venv` | simulator workers, `gen-tasks`, `droid-rollout` | `workers.worker_python` (the default in `mrrobo/config.py` is a machine path; override it in the config), `$ARENA_ROOT`, else the installed `isaaclab_arena` package |
| Base CPython 3.12 (uv-managed) | the repo's `.venv` (CLI) and `.venv-learner` (vLLM and trainer), and Arena's `.venv` | `home =` in each venv's `pyvenv.cfg`; venv scripts' shebangs and `.pth` files also hold absolute paths |
| Hugging Face cache with the pinned Qwen3.5-4B revision | vLLM and the trainer (run offline) | `$HF_HOME`, with `HF_HUB_OFFLINE=1` |
| Learner caches (vLLM, Triton, torch compile) and solved object layouts | learner; workers | `$XDG_CACHE_HOME`; layouts: `$MRROBO_LAYOUT_CACHE`, else `$XDG_CACHE_HOME/mrrobo/layouts` |
| Isaac Sim user caches and Omniverse settings | direct simulator workers, which inherit the launching shell's environment | under `$HOME` (`.cache/ov`, `.local/share/ov`, `.nv`, `.nvidia-omniverse`); empty caches only slow the first start |
| Rootless Podman with GPUs exposed through CDI, its image storage, and the built worker images | Harbor runs (`harbor run -p harbor/droid ...`) | the user's Podman configuration; images belong to the user who built them and are rebuilt, not copied, for another account |
| Isaac Sim cache shared by Harbor trials | Harbor runs | `$MRROBO_ISAAC_CACHE` |
| Run outputs: demonstrations, adapters, optimizer state, GRPO schedules | resuming and continuing runs | `out_dir` and the `init_adapter`, `manifests` and `schedule` paths in each config, relative to the working directory |

After moving, check that no copied text file still names the old location
(`grep -rlI <old path>` over the repo, its worktrees, the venvs and the Arena checkout), and that
`<venv>/bin/python -c "import torch, vllm"` and the Arena venv's `python -c "import isaaclab_arena"` start.
