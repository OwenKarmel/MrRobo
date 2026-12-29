# MrRobo
> "Domo arigato, Mr. Roboto!" - Styx.

MrRobo packages tasks from Isaac Lab-Arena as Harbor tasks, allowing LLMs to perform
robotics tasks using the inspect-robots harness. A wrapper points to the original 
Arena graph, keeps its joint-position controller, and judges success based on Arena's 
episode result. The worker needs Arena with RoboLab and its OpenPI client 
installed.

## Agent isolation

The [verification report](docs/verification/README.md) covers 158 generated
task configurations. Review the [Lean proof](docs/verification/All.lean)
and [task index](docs/verification/All.manifest.json) to see which permissions
were checked for each configuration.

See the [confinement contract, proofs and deployment conditions](docs/confinement.md)
before running untrusted policies. Generated Inspect Robots and Rigd Harbor
tasks separate the guest, simulator and verifier. Lean checks confinement
for arbitrary histories in the permission model. Z3 checks the corresponding
interface decisions. The result depends on the trusted runtime and operator
assumptions in the contract. It does not certify a kernel or physical robot.

Use Harbor 0.30.0 and regenerate any older tasks. Rebuild the simulator image
from this checkout with the required offline assets. The native OpenPI runner
and in-process Python policies are for trusted use.

## Status

Partially implemented: native RoboLab DROID task catalog, 19 DROID tasks for LLM agents in Harbor,
and SFT + GRPO training of a Qwen3.5-4B agent on them.

To be implemented: custom tasks (EHSBench).

## Bimanual reBot with Rigd

[Rigd](docs/rigd.md) exposes two SocketCAN buses and three V4L2 cameras to arbitrary agent harnesses.
Use the CPU backend for development and the Isaac backend for simulated tabletop tasks.
Hardware forwarding and supervised direct mode still require rig validation.
Run `mrrobo` to open the [operator terminal](docs/rigd.md#operator-terminal).
Use `mrrobo --graphics` for inline photos in Kitty. Press **D** to preview the bench cameras and check CAN. **U** opens a confirmation for down links.
Press **B** to choose simulation or physical hardware for Rigd or Inspect Robots.
Press **M** to [connect a model](docs/rigd.md#model-profiles) using Gemini or ChatGPT sign-in, an API key or a local endpoint.
Use **T** to browse tasks. Both physical backends share a catalog. Press **A** to add or **E** to edit, then **Ctrl+S** to save. Both simulation pickers are read-only.
[Inspect Robots · Physical ReBot](docs/rigd.md#inspect-robots-on-the-physical-rebot)
uses Docker Compose, the two bench arms, three C270 cameras and an operator grade.
Run `scripts/rigd-smoke.sh` for an isolated two-bus test or follow the
[Harbor quickstart](docs/rigd.md#harbor) for a complete CPU trial with a separate verifier.

The [ReBot DROID guide](docs/rebot.md) covers the scripted Inspect Robots oracle and the
camera and CAN policy for continuous Rigd simulation on all 29 RoboLab tasks.

## When to use Harbor

Every LLM-agent episode runs the same code (`mrrobo.train.worker.run_episode`), in one of two ways:

| | Harbor (`harbor run -p harbor/droid ...`) | Direct workers (`mrrobo droid ...`) |
|---|---|---|
| Use for | **headline results**, and anything others should reproduce | training, demonstrations, quick checks |
| Isolation | fresh agent and simulator containers per trial, scored in a separate verifier | simulators stay open between episodes |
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

`harbor/droid/` contains 19 generated Inspect Robots tasks for rootless Podman.
The host runs Harbor and any model adapter. The worker runs Isaac and the
[Inspect policy interpreter](docs/inspect-confinement.md). The guest receives
a single chat socket at `/policy/agent.sock` and no simulator files, host cache
mounts, model credentials or network route.

Use Python 3.12, the project package and `harbor==0.30.0` in the same host
environment. The simulator needs a trusted, locally available Isaac 6.2
asset tree with the required `Isaac/IsaacLab/Arena`, `Isaac/Props` and
`Isaac/Materials` files. Supply that directory as the second build context.
Keep mesh and texture paths intact. Check that all referenced assets are
available locally. The simulator has no runtime download access.
For a worker that needs a different CUDA build of PyTorch, supply the
matching index with the first build's `TORCH_CUDA` argument, for example
`--build-arg TORCH_CUDA=cu128`.

```sh
uv pip install -e '.[verification,rebot]'
podman build -f docker/mrrobo-worker.Dockerfile --build-arg ARENA_IMAGE=isaaclab_arena:a72262a0f1 \
  -t localhost/mrrobo-worker:base .
podman build -f docker/mrrobo-offline.Dockerfile --network=none \
  --build-arg WORKER_IMAGE=localhost/mrrobo-worker:base \
  -t localhost/mrrobo-worker:latest "$ISAAC_ASSETS"
```

Set `MRROBO_GPU` to the allocated CDI device index. For Docker instead of
Podman, regenerate without `--rootless-podman` and choose the local image
with `--image`. To generate a separate task tree from the checked-in scenes,
run the following commands. Add `--rebot` for the [bimanual
embodiment](docs/rebot.md) with its assets in the worker image.

```sh
python -m mrrobo.harbor.droid_tasks harbor/droid build/isolated-droid --rootless-podman \
  --image localhost/mrrobo-worker:latest
python -m verification build/isolated-droid/banana_in_bowl
```

The [GPU smoke suite](docs/confinement.md#reproduce) can exercise the
model interface and simulated Rigd without a live policy server.

Run the trusted reference policy by enabling the oracle for this invocation
only. Harbor executes the guest start script and the private worker runs the
privileged policy. Keep this option off for agent evaluations.

```sh
MRROBO_ORACLE=1 harbor run -p harbor/droid -a oracle -e podman --force-build \
  --ek auto_mounting=false --override-gpus 0 --cpus ignore --memory ignore \
  -n 1 -k 1 -o runs/droid-oracle-harbor/jobs
```

For a model evaluation, serve the policy proxy on the host and use the trusted
Harbor adapter. Set the URL to the run config's proxy port.

```sh
# In a separate terminal, start the proxy with the desired run configuration.
mrrobo proxy "$RUN_CONFIG" --adapter "$ADAPTER_DIR"

harbor run -p harbor/droid -a mrrobo.harbor.agent:MrroboAgent -e podman --force-build \
  --ek auto_mounting=false --override-gpus 0 --cpus ignore --memory ignore \
  -n 1 -k 1 -o runs/headline/jobs \
  --ae MRROBO_BASE_URL=http://127.0.0.1:8400/v1 --ae MRROBO_SEED=10000 \
  --ae MRROBO_CALL_BUDGET=50 --ae MRROBO_MIN_ENV_STEPS=2000
```

Repeat with other seeds as needed. The worker keeps layouts private to the
trial. The verifier reads `/inspect-export/result.json`. Harbor stores the
export under the trial's `artifacts/inspect-export/` directory on the host.
A Franka oracle run also includes `agent_view.jsonl` with tool calls and
`inspect/` with the Inspect log and camera frames. Treat these records as
private. The headline `reward` is binary success. Additional fields report
partial credit and policy usage.

### Training

For parallel Isaac rollouts, physics comparisons and a local continuation from
the published step-20 DROID adapter, see the [throughput guide](benchmarks/README.md).
Existing configurations keep scalar rollouts and a single learner unless you opt in.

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

Everything a run needs sits under one root directory (by default the one holding this checkout):

```
<root>/MrRobo              this repository, its worktrees, .venv (CLI) and .venv-learner (vLLM, trainer)
<root>/MrRobo/.scratch     Hugging Face cache, learner caches, temporary files, the simulators' $HOME
<root>/IsaacLab-Arena      Arena checkout (RoboLab tasks, OpenPI client) and its .venv, the workers' Python
<root>/python              uv-managed CPython 3.12 that the three venvs are built on
```

`source scripts/env.sh` exports the matching variables (`MRROBO_ROOT`, `ARENA_ROOT`, `HF_HOME`,
`XDG_CACHE_HOME`, `TMPDIR`, `MRROBO_WORKER_HOME`, `MRROBO_ISAAC_CACHE`, `PYTHONPATH`); `mrrobo.paths`
applies the same defaults in Python. Override any of them to put one piece elsewhere.
`workers.worker_python` is only needed in a config to use a different simulator Python.

Outside the root: Harbor runs need rootless Podman with GPUs exposed through CDI, and the worker images
it builds belong to the user who built them (another account rebuilds them). Run outputs that configs
name (`init_adapter`, `manifests`, `schedule`) are relative to the working directory.

To move the root: copy it whole, then replace the old root path in the venvs' text files
(`pyvenv.cfg`, `bin/` scripts, `.pth` files and editable-install finders), since venvs store absolute
paths. Check with `grep -rlI <old root>` and by starting `.venv-learner/bin/python -c "import vllm"`
and `IsaacLab-Arena/.venv/bin/python -c "import isaaclab_arena"`.
