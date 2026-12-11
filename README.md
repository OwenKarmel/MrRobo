# MrRobo
> "Domo arigato, Mr. Roboto!" - Styx.

MrRobo packages tasks from Isaac Lab-Arena as Harbor tasks, allowing LLMs to perform
robotics tasks using the inspect-robots harness. A wrapper points to the original 
Arena graph, keeps its joint-position controller, and judges success based on Arena's 
episode result. The worker needs Arena with RoboLab and its OpenPI client 
installed.

## Status

Partially implemented: native RoboLab DROID task catalog, 19 DROID tasks for LLM agents in Harbor,
and SFT + GRPO training of a Qwen3.5-4B agent on them. The same tasks for any agent harness (Claude Code,
Codex, Gemini CLI, Kimi CLI) through `robotd`, which also drives the bimanual reBot rig (see the end).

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

## Agent harnesses without inspect-robots (robotd)

`mrrobo.robotd` is a robot server that any agent harness can drive: Claude Code, Codex, Gemini
CLI, Kimi CLI, or any MCP client. It is an alternative to inspect-robots' agent loop, which allows
one `move_to` per model turn. An agent here can send as many commands per turn as it likes, from
a batch, from several tool calls, or from scripts and tools it writes itself. The scene, success
check and partial-credit terms are the ones the inspect-robots path uses.

The server owns one robot and exposes a small low-level API, as a `robot` command, a Python client
(`mrrobo.robotd.client`) and an MCP server (`robot-mcp`):

| command | what it does |
|---|---|
| `info`, `state`, `look` | arms, workspace and frame; measured and commanded poses; camera images (PNG) |
| `go` | smooth (minimum-jerk) motion of one or more arms to absolute poses; refuses poses outside the workspace or out of reach instead of approximating them |
| `grip`, `joints`, `wait` | gripper 0..1, joint targets in degrees (arms that have them), hold still |
| `run` | a list of commands in one request |
| `done` | end the episode |

Targets stream to the robot at the rate VLA policies run at on it: 15 Hz for the simulated DROID
Franka (DROID's recording rate, which π0.5-DROID uses) and 30 Hz for the reBot arms (LeRobot's
recording rate). Rotations are absolute: a pose names the same orientation whatever the arm did
before. The episode budget is robot motion time (control steps), not model calls. In simulation
the world waits while the model thinks.

Backends (`python -m mrrobo.robotd serve --backend ...`):

- `arena`: the DROID tasks in Isaac Lab-Arena (`ArenaEmbodiment`). One arm, `[x, y, z, yaw]`.
- `rebot`: the bimanual reBot Arm B601-RS rig for EHSBench, through LeRobot. Arms `left` and
  `right`, `[x, y, z, roll, pitch, yaw]` in one table frame, IK on Seeed's URDF. Fill in the values
  marked MEASURE/CHECK in `configs/rebot_b601_rs_bimanual.yaml` first. Success cannot be detected
  on hardware, so an operator records it.
- `fake`: a CPU stand-in with a toy task, for checking a harness without a GPU.

`python -m mrrobo.robotd.smoke --url <server>` checks a running server: a 3 cm move up and back
and a gripper cycle on each arm. This is safe on the rig if the space above each gripper is clear.

### Harbor tasks for agent harnesses

`harbor/droid-agentic/` holds the 19 DROID tasks for agent harnesses, and `harbor/fake-agentic/`
holds the stand-in's touch task (one arm, and bimanual) with a reference solution. Regenerate them
after changing `mrrobo/robotd/client.py` or `mcp.py`:

```sh
python -m mrrobo.harbor.agentic_tasks droid harbor/droid harbor/droid-agentic
python -m mrrobo.harbor.agentic_tasks fake harbor/fake-agentic [--arms bimanual --orientation rpy]
```

Each task runs two containers. `main` is the agent's: the client and the MCP server (registered in
`task.toml`), with no simulator, scene file or solution. `robot` runs the server on the
`mrrobo-worker` image, or on Python alone for the fake. The verifier asks the server for the
outcome and reports `reward` (success), the partial-credit terms, `robot_seconds` and `commands`.
Episode settings come from the host environment: `MRROBO_SEED` (default: the scene's first
seed), `MRROBO_MAX_STEPS` (default 180 s of motion at 15 Hz) and `MRROBO_VIEW`. Rebuild
`mrrobo-worker` after changing `mrrobo` so the image has `robotd`.

Run each model through its own harness, on the same seeds and step budget:

```sh
export MRROBO_GPU=0 MRROBO_ISAAC_CACHE=$HOME/isaac-cache MRROBO_SEED=0
H="harbor run -p harbor/droid-agentic -e podman --override-gpus 0 --cpus ignore --memory ignore -n 2 -k 1 -o runs/agentic/jobs"
# Claude, with a Claude account login: run `claude setup-token` once and export the token it prints
CLAUDE_CODE_OAUTH_TOKEN=... $H -a claude-code -m anthropic/claude-opus-5-5 --ae CLAUDE_FORCE_OAUTH=1 --job-name claude-s0
# GPT models (Astra, Sol), with a ChatGPT account login: run `codex login` once
CODEX_FORCE_AUTH_JSON=1 $H -a codex -m openai/<model> --job-name astra-s0
# Gemini: API key, or GEMINI_FORCE_OAUTH=1 after logging in with gemini-cli
GEMINI_API_KEY=... $H -a gemini-cli -m gemini/<model> --job-name gemini-s0
# Open-weights vision models (e.g. Kimi K2.5) on an OpenAI-compatible server such as vLLM
$H -a kimi-cli -m openai/<served model name> --base-url http://host.containers.internal:8000/v1 \
   --api-key-name VLLM_API_KEY --job-name kimi-s0
```

Without a login, pass an API key: `ANTHROPIC_API_KEY` for Claude Code, `OPENAI_API_KEY` for Codex.
`harbor agent auth <agent>` lists each agent's options. The tasks' default bridge network cannot reach a model
server on the host's loopback; for one, generate them with `--host-network` (the agent container
joins the host network and the robot publishes its port on 127.0.0.1 only), and run each concurrent
Harbor job with `-n 1` and its own `MRROBO_ROBOT_PORT`. Only use open-weights models that accept
images: the agent needs the camera images to see the scene. The fake tasks check the plumbing on
the CPU: `harbor run -p harbor/fake-agentic -a oracle -e podman --cpus ignore --memory ignore`.

### On the reBot rig

The server runs on the machine wired to the arms. Agents reach it over the network, and the
operator resets and judges each episode:

```sh
export MRROBO_ROBOTD_ADMIN_TOKEN=<secret>   # the operator's only; never give it to the agent
python -m mrrobo.robotd serve --backend rebot --config configs/rebot_b601_rs_bimanual.yaml \
    --task fold_towel --instruction "Fold the towel in half" --log runs/rig/fold_towel.jsonl
python -m mrrobo.harbor.agentic_tasks real harbor/ehs-real/fold_towel \
    --instruction "Fold the towel in half" --robot-url http://<rig>:7311
harbor run -p harbor/ehs-real -a claude-code ... -n 1       # one trial at a time
python -m mrrobo.robotd judge --url http://<rig>:7311 --success yes   # within 4 minutes of the end
python -m mrrobo.robotd reset --url http://<rig>:7311 --seed 1        # after resetting the scene
```

The same task directories and agent commands work on the rig and in simulation; only the server's
backend changes. Real tasks give the verifier 15 minutes, and it waits up to
`MRROBO_JUDGE_TIMEOUT_S` (default 240 s) for the operator's verdict.
