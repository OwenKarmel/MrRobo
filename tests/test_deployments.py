"""Mutate rendered projects in memory. Nothing is started or deployed."""

import shutil
from copy import deepcopy
from pathlib import Path

import pytest

from mrrobo.harbor.agentic_tasks import generate
from mrrobo.harbor.droid_tasks import harborize

SCENE = Path(__file__).parents[1] / "harbor/droid/banana_in_bowl"


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    pytest.importorskip("z3")
    pytest.importorskip("harbor")
    if not (shutil.which("docker-compose") or shutil.which("docker")):
        pytest.skip("Compose is required to render deployments")
    from verification.deployments import Task, extract, render

    root = tmp_path_factory.mktemp("deployments")
    tasks = {}
    for mode in ("inspect-robots", "rig-fake", "rig-sim", "rig-real", "rig-direct"):
        path = root / mode
        if mode == "inspect-robots":
            harborize(SCENE, path, "test:latest")
        else:
            generate(path, mode, mjpeg_devices=mode == "rig-sim")
        task = Task(path)
        project, judge = render(task), render(task, verifier=True)
        extract(mode, task, project, judge)
        tasks[mode] = task, project, judge
    return tasks


@pytest.mark.parametrize(("mode", "role", "path", "replacement"), [
    ("inspect-robots", "inspect", ("command",), ["sleep", "infinity"]),
    ("inspect-robots", "inspect", ("volumes", 0, "read_only"), True),
    ("inspect-robots", "inspect", ("build", "dockerfile"), "Dockerfile"),
    ("inspect-robots", "inspect", ("cap_add",), ["NET_ADMIN"]),
    ("inspect-robots", "inspect", ("environment", "UNMODELED"), "yes"),
    ("inspect-robots", "main", ("volumes", 0, "read_only"), False),
    ("inspect-robots", "main", ("privileged",), True),
    ("inspect-robots", "verifier", ("network_mode",), "host"),
    ("inspect-robots", "verifier", ("volumes",), []),
    ("rig-sim", "rig", ("command", 9), "real"),
    ("rig-sim", "rig", ("cap_drop",), []),
    ("rig-sim", "rig", ("devices", 0, "source"), "/dev/other"),
    ("rig-sim", "rig", ("security_opt",), []),
    ("rig-sim", "rig", ("volumes", 0, "source"), "/other/trial"),
    ("rig-sim", "bus", ("healthcheck",), {"test": ["CMD", "true"]}),
    ("rig-sim", "bus", ("network_mode",), "host"),
    ("rig-sim", "bus", ("volumes", 0, "source"), "cameras"),
    ("rig-sim", "bus", ("environment",), {"UNMODELED": "yes"}),
    ("rig-sim", "bus", ("cap_add",), ["SYS_ADMIN"]),
    ("rig-sim", "rig", ("volumes", 1, "read_only"), False),
    ("rig-sim", "rig", ("cap_add",), ["NET_ADMIN"]),
    ("rig-sim", "main", ("network_mode",), "service:rig"),
    ("rig-sim", "main", ("volumes", 0, "source"), "bus"),
    ("rig-sim", "rig", ("network_mode",), "host"),
    ("rig-fake", "rig", ("command", 4), "--other"),
    ("rig-fake", "main", ("devices", 1, "source"), "/dev/video12"),
    ("rig-real", "main", ("network_mode",), "service:rig"),
    ("rig-real", "rig", ("build", "args", "COLLECT_UID"), "0"),
    ("rig-direct", "rig", ("build", "args", "COLLECT_GID"), "0"),
    ("rig-real", "rig", ("volumes", 0, "read_only"), False),
    ("rig-real", "rig", ("volumes", 0, "bind"), {"propagation": "rshared"}),
    ("rig-direct", "rig", ("volumes", 0, "source"), "/operator"),
    ("rig-direct", "main", ("environment", "RIG_ADMIN_TOKEN"), "secret"),
])
def test_reject_rendered_drift(rendered, mode, role, path, replacement):
    from verification.deployments import extract

    task, env, verifier = rendered[mode]
    project, grade = deepcopy(env), deepcopy(verifier)
    field = grade["services"]["main"] if role == "verifier" else project["services"][role]
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = replacement
    with pytest.raises(ValueError):
        extract(mode, task, project, grade)
