"""Check that the trusted services still match the installed task generators.

This checks for stale or altered recipes before passing them to Compose. It
does not authenticate an operator's base images, scenes or host settings.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.harbor import physical_prompt
from mrrobo.harbor.isolation import require, validate


def _regenerate(task: Path, mode: str, fresh: Path) -> None:
    env = task / "environment"
    services = yaml.safe_load((env / "docker-compose.yaml").read_text())["services"]
    if mode == "inspect-robots":
        from mrrobo.harbor.droid_tasks import harborize

        worker = services["inspect"]
        first = (env / "Dockerfile.inspect").read_text().splitlines()[0]
        match = re.fullmatch(r"FROM ([a-zA-Z0-9][a-zA-Z0-9._/:@-]*)", first)
        if not match:
            raise ValueError("expected a single worker image reference")
        harborize(
            task, fresh, match[1], rootless_podman="devices" in worker,
            rebot=worker["environment"]["MRROBO_EMBODIMENT"] == "rebot",
        )
        return

    from mrrobo.harbor.agentic_tasks import DEVICE_NOTICE, generate

    args = services["rig"].get("command", [])
    require(isinstance(args, list) and all(isinstance(v, str) for v in args), "invalid rig command")
    options = {}
    if mode in {"rig-direct", "rig-real"}:
        metadata = tomllib.loads((task / "task.toml").read_text())["metadata"]
        prompt = (task / "instruction.md").read_text(encoding="utf-8")
        if mode == "rig-real":
            require(metadata.get("prompt_version") == physical_prompt.VERSION, "stale physical prompt version")
            options["instruction"] = physical_prompt.task_text(prompt)
        else:
            options["instruction"] = prompt.removesuffix(DEVICE_NOTICE)
        options["task"] = metadata["rig_task"]
    if "--task" in args:
        options["task"] = args[args.index("--task") + 1]
    if "--droid-scene" in args:
        options["droid_scene"] = SceneSpec.load(env / "rig/src/scene.json")
    if "--wall-limit" in args:
        options["wall_limit"] = json.loads(args[args.index("--wall-limit") + 1])
    options["cpu_only"] = mode == "rig-fake" and "devices" not in services["main"]
    options["mjpeg_devices"] = "--mjpeg-devices" in args
    generate(fresh, mode, **options)


def _files(task: Path) -> set[Path]:
    files = set()
    for root in ("environment", "tests"):
        for path in (task / root).rglob("*"):
            if not path.is_dir():
                require(path.is_file(), f"unexpected file type {path}")
                files.add(path.relative_to(task))
    return files


def verify_sources(task: Path) -> str:
    """Check the task, both build contexts and the copied service source code.

    The agent solution may be arbitrary. Only the operator supplies the scene,
    task settings and build inputs. Compare bytes, including Compose files, so
    that alternate parsers cannot give duplicate keys different meanings.
    """
    require(not task.is_symlink() and not (task / ".env").exists(), "unexpected task link or .env")
    for path in task.rglob("*"):
        require(not path.is_symlink(), f"unexpected link {path}")
    mode = validate(task)
    with TemporaryDirectory() as tmp:
        fresh = Path(tmp) / "task"
        _regenerate(task, mode, fresh)
        paths = _files(fresh)
        require(_files(task) == paths, f"unexpected build context in {task}")
        for name in paths:
            require((task / name).read_bytes() == (fresh / name).read_bytes(), f"stale task file {task / name}")
        config = tomllib.loads((task / "task.toml").read_text())
        expected = tomllib.loads((fresh / "task.toml").read_text())
        require(config["environment"] == expected["environment"], "unexpected resources or health check")
    return mode
