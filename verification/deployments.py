"""Extract normalized capabilities from Harbor's rendered Compose projects.

Trusted input consists of the task sources and images built from this revision.
The guest itself may be arbitrary code. Do not run Compose on untrusted tasks.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.task.task import Task
from harbor.models.trial.paths import EnvironmentPaths, TrialPaths
from harbor.trial.artifact_handler import ArtifactHandler, effective_artifact_service

from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.harbor.isolation import require
from mrrobo.harbor.recipes import verify_sources
from mrrobo.rigd.access import ROUTES
from mrrobo.train.inspect_policy import TOOLS
from verification.inspect_confinement import verify_scene
from verification.scorers import operations
from verification.services import check_bus, check_services

# Concrete substitutions for trusted parameters. The raw validator separately
# checks where each substitution is allowed to occur. No host secrets needed.
EXAMPLE = {
    "MRROBO_GPU": "0",
    "RIG_CAM_TOP": "/dev/video12",
    "RIG_CAM_LEFT": "/dev/video14",
    "RIG_CAM_RIGHT": "/dev/video16",
    "RIG_TRIAL": "fresh",
    "RIG_LOG": "/private/episodes",
    "RIG_COLLECT_DIR": "/private/collect",
    "MRROBO_WORKER_UID": "1000",
    "MRROBO_WORKER_GID": "1001",
    "RIG_ADMIN_TOKEN": "operator-only",
    "RIG_HMAC_KEY": "operator-only",
    "HARBOR_VERSION": "0.30.0",
}

OPERATIONS = {
    "/health": "health", "/safety": "safety", "/end": "endRig", "/park": "park",
    "/estop": "estop", "/judge": "judge", "/result": "evidence", "/log": "privateData",
    "/reset": "reset", "/hold": "hold", "/cancel": "cancelPark", "/release": "releaseGrip",
}
TOOL_EFFECTS = {"move_to": "move", "sleep": "pause", "done": "terminate", "give_up": "terminate"}


def render(task: Task, verifier: bool = False) -> dict:
    """Use Harbor's production merge order, mounts, resources, and startup env.

    There is no daemon interaction. Both local backends use this class with
    Compose V2. Unknown schemas and major changes to the backend must fail.
    """
    require(version("harbor") == "0.30.0", "the renderer requires Harbor 0.30.0")
    directory = task.paths.tests_dir if verifier else task.paths.environment_dir
    config = task.config.verifier.environment if verifier else task.config.environment
    name = "verifygrade" if verifier else "verifytrial"
    compose = ["docker-compose"] if shutil.which("docker-compose") else ["docker", "compose"]
    with TemporaryDirectory() as tmp:
        env = DockerEnvironment(directory, "verify", name, TrialPaths(Path(tmp)), config)
        try:
            env._resources_compose_path = asyncio.run(env._write_resources_compose_file())
            env._mounts_compose_path = env._write_mounts_compose_file()
            env._env_compose_path = env._write_env_compose_file()
            args = [*compose, "--project-name", name, "--project-directory", str(directory)]
            for path in env._docker_compose_paths:
                args.extend(["-f", str(path)])
            variables = dict(PATH=os.environ["PATH"], HOME=tmp, **EXAMPLE)
            variables.update(env._compose_env_vars(include_os_env=False))
            result = subprocess.run(
                [*args, "config", "--format", "json"], cwd=directory,
                env=variables, timeout=30, check=True, stdout=subprocess.PIPE,
            )
            return json.loads(result.stdout)
        finally:
            env._cleanup_env_compose_file()
            env._cleanup_mounts_compose_file()
            env._cleanup_resources_compose_file()


def _api(listener: str) -> tuple[str, ...]:
    # Maximize adversary authority: include both results of authentication.
    return tuple(sorted({OPERATIONS.get(path, "unknown")
                         for (role, *_), path in ROUTES.items() if role == listener}))


def _bool(b: bool) -> str:
    return "true" if b else "false"


def _rights(items: tuple[str, ...]) -> str:
    return "[" + ", ".join("." + x for x in items) + "]"


@dataclass(frozen=True)
class Deployment:
    profile: str
    network: str
    mounts: tuple[tuple[str, bool], ...]
    caps_dropped: bool
    nnp: bool
    devices: tuple[str, ...]
    environment: tuple[str, ...]
    separate: bool
    transfers: str
    reads: tuple[tuple[str, ...], ...]
    writes: tuple[tuple[str, ...], ...]

    def lean(self) -> str:
        # Never splice input from a task or model into Lean source. Every
        # identifier comes from a closed translation below or a fixed map.
        mounts = ", ".join(f"⟨.{name}, {_bool(rw)}⟩" for name, rw in self.mounts)
        tools = tuple(sorted({TOOL_EFFECTS.get(name, "unknown") for name in TOOLS}))
        return f"""{{
  network := .{self.network}
  mounts := [{mounts}]
  capabilitiesDropped := {_bool(self.caps_dropped)}
  noNewPrivileges := {_bool(self.nnp)}
  directGateway := {_bool(self.profile == "direct")}
  devices := {_rights(self.devices)}
  environment := {_rights(self.environment)}
  separateVerifier := {_bool(self.separate)}
  transfers := {self.transfers}
  verifierReads := {json.dumps(self.reads)}
  verifierWrites := {json.dumps(self.writes)}
  tools := {_rights(tools)}
  publicAPI := {_rights(_api('tcp'))}
  operatorAPI := {_rights(_api('operator'))}
  collectorAPI := {_rights(_api('collector'))}
}}"""


def _mount(project: dict, mount: dict, worker: dict) -> tuple[str, bool]:
    if mount["type"] != "volume":
        return "host", True
    name = mount["source"]
    if name not in ("policy", "cameras", "bus") or project["volumes"].get(name) != {"name": f"verifytrial_{name}"}:
        return "reused", True
    target = "/" + name
    require(mount["target"] == target and not mount.get("volume"), "unexpected mount mapping")
    require(any(v.get("type") == "volume" and v["source"] == name and v["target"] == target
                and not v.get("volume") for v in worker.get("volumes", [])), "no trusted volume producer")
    return name, mount.get("read_only") is not True


def _device(device: dict) -> str:
    for i, name in enumerate(("TOP", "LEFT", "RIGHT")):
        if device == {"source": EXAMPLE[f"RIG_CAM_{name}"], "target": f"/dev/video{2*i}", "permissions": "rw"}:
            return "camera"
    return "hostDevice"


def _kernel(service: dict) -> tuple[bool, bool]:
    return (service.get("cap_drop") == ["ALL"] and not service.get("cap_add"),
            service.get("security_opt") == ["no-new-privileges:true"])


# Reject every unmodelled option. In particular: pid, ipc, privileged, ports,
# networks, group_add, extra_hosts, userns_mode, runtime, secrets, configs, gpus.
_BASE = {"build", "pull_policy", "command", "entrypoint", "cap_add", "cap_drop", "security_opt",
         "cpus", "mem_limit", "network_mode"}
_MAIN = _BASE | {"volumes", "devices", "depends_on", "labels", "environment"}
_WORKER = _MAIN | {"shm_size", "deploy"}


def _root(path: Path) -> str:
    # Use only the fixed path vocabulary, even for optional task directories.
    parts = path.parts[1:] if path.is_absolute() else path.parts
    known = {"inspect-export", "rig-export", "logs", "artifacts", "verifier", "agent"}
    require(bool(parts) and set(parts) <= known, "unrecognized artifact directory")
    return json.dumps(parts)


def _transfers(task: Task, role: str) -> str:
    """Include the implicit main artifact and both phases of Harbor's transfer."""
    source = EnvironmentPaths.for_os(task.config.environment.os)
    target = EnvironmentPaths.for_os(task.config.verifier.environment.os)
    handler = ArtifactHandler(artifacts=task.config.artifacts, logger=logging.getLogger(__name__))
    convention = source.artifacts_dir.as_posix()
    entries = handler._normalized_artifacts(None, convention)
    require([effective_artifact_service(e) for e in entries] == ["main", role],
            "unexpected artifact producers")
    require(entries[0].source == convention and not any(e.destination or e.exclude for e in entries),
            "unexpected artifact selection")

    paths = TrialPaths(Path("."))

    def host(e):
        return _root(handler._host_path(paths.artifacts_dir, e, convention))

    def uploaded(e):
        path = handler._upload_target_source(
            e, source_convention=convention, target_convention=target.artifacts_dir.as_posix()
        )
        return _root(Path(path))

    guest, worker = entries
    return (
        f"⟨{host(guest)}, {uploaded(guest)}, .{role}, {_root(Path(worker.source))}, "
        f"{host(worker)}, {uploaded(worker)}, {_root(Path(target.verifier_dir))}, "
        f"{_root(paths.agent_dir)}, {_root(paths.verifier_dir)}⟩"
    )


def extract(mode: str, task: Task, project: dict, grade: dict) -> Deployment:
    require(set(project) <= {"name", "services", "volumes"} and set(grade) == {"name", "services"},
            "unexpected top-level Compose option")
    require(set(grade["services"]) == {"main"}, "unexpected verifier service")
    judge = grade["services"]["main"]
    require(set(judge) <= _BASE and _kernel(judge) == (True, True)
            and judge.get("network_mode") == "none", "unexpected verifier access")
    role = "inspect" if mode == "inspect-robots" else "rig"
    virtual = mode in {"rig-sim", "rig-fake"}
    services = {"main", role, "bus"} if virtual else {"main", role}
    require(set(project["services"]) == services, "unexpected trial service")
    main, worker = (project["services"][k] for k in ("main", role))
    volumes = {"bus"} if virtual else set()
    if main.get("volumes"):
        volumes.add("policy" if role == "inspect" else "cameras")
    require(project.get("volumes", {}) == {k: {"name": f"verifytrial_{k}"} for k in volumes},
            "expected project-scoped volumes")
    if virtual:
        check_bus(project["services"]["bus"], task.paths.environment_dir)
    require(set(main) <= _MAIN and set(worker) <= _WORKER, "unmodelled service field")
    check_services(mode, task.paths.environment_dir, main, worker, judge, EXAMPLE)
    video = "native" if main.get("devices") else "streams" if virtual and main.get("volumes") else "none"
    check = task.config.environment.healthcheck
    expected = f"python3 -I -S /opt/preflight.py {mode} {video}"
    if mode == "rig-real":
        expected += " && rm -f /opt/ready.sh && rm /opt/preflight.py"
    require(check and check.command == expected,
            "unexpected guest preflight")
    require(main["build"] == {"context": str(task.paths.environment_dir), "dockerfile": "Dockerfile"}
            and judge["build"] == {"context": str(task.paths.tests_dir), "dockerfile": "Dockerfile"},
            "unexpected build contexts")
    network = {"none": "none", "service:bus": "virtualBus", "service:rig": "worker"}.get(
        main.get("network_mode"), "routed"
    )
    devices = {_device(d) for d in main.get("devices", [])}
    if mode in ("rig-real", "rig-direct"):
        # The host attaches only the two vxcan peers after container creation.
        devices.add("can")
    public_env = {f"RIG_{k}_{i}" for k in ("ID", "PATH") for i in (0, 2, 4)} | {"RIG_MJPEG_DEVICES"}
    unrecognized = set(main.get("environment", {})) - public_env
    return Deployment(
        "direct" if mode == "rig-direct" else role, network, tuple(_mount(project, v, worker) for v in main.get("volumes", [])),
        *_kernel(main), tuple(sorted(devices)), ("credentials",) if unrecognized else (),
        task.config.verifier.environment_mode == "separate",
        _transfers(task, role),
        *operations(task.paths.tests_dir / "test.sh", role),
    )


def read(task_dir: Path) -> Deployment:
    task_dir = task_dir.absolute()
    mode = verify_sources(task_dir)
    task = Task(task_dir)
    project = render(task)
    if mode == "inspect-robots":
        worker = project["services"]["inspect"]
        binding = worker["environment"]["MRROBO_EMBODIMENT"]
        require(binding in ("franka", "rebot"), "unexpected embodiment")
        verify_scene(SceneSpec.load(task_dir), rebot=binding == "rebot")
    return extract(mode, task, project, render(task, verifier=True))
