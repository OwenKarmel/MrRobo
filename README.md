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
