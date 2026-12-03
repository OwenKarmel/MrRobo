"""Generate Harbor task directories from a YAML spec.

A spec has ``families`` (one Arena scene + instruction template each) and ``tasks`` (a family
plus template variables, optionally a ``matrix`` that expands into one task per combination)::

    families:
      pickplace:
        arena_env: pick_and_place_maple_table
        arena_args: ["--pick_up_object", "{object}", "--destination_location", "{container}"]
        instruction: "Put the {object_text} in the {container_text}."
        goals: [{object: "{object}", destination: "{container}"}]
        level: 1
    tasks:
      - family: pickplace
        split: train
        matrix: {object: [...], container: [...]}

Generation refuses a task set in which train and eval share any (Arena scene, object) pair.
Acceptance (the oracle solving every task on 10 of 10 seeds) is a separate GPU step:
``mrrobo gen-tasks --verify``.
"""

from __future__ import annotations

import itertools
import re
import json
import shutil
from dataclasses import replace
from pathlib import Path
from string import Template
from typing import Any

import yaml

from mrrobo.embodiments.scene_spec import Goal, SceneSpec

TEMPLATES = Path(__file__).parent / "templates"
_ASSET_SUFFIX = re.compile(r"(_\d+)?_(ycb|hope|hot3d|objaverse|vomp|fruits_veggies|handal)?_?robolab$")


def short_name(asset: str) -> str:
    """``tomato_soup_can_ycb_robolab`` -> ``tomato-soup-can``, for task directory names."""
    return _ASSET_SUFFIX.sub("", asset).replace("_", "-")


def _fmt(value: Any, variables: dict[str, Any]) -> Any:
    if isinstance(value, str):
        return value.format(**variables)
    if isinstance(value, list):
        return [_fmt(v, variables) for v in value]
    if isinstance(value, dict):
        return {k: _fmt(v, variables) for k, v in value.items()}
    return value


def _expand(task: dict[str, Any]) -> list[dict[str, Any]]:
    matrix = task.get("matrix")
    if not matrix:
        return [dict(task.get("vars", {}))]
    keys = list(matrix)
    out = []
    for combo in itertools.product(*(matrix[k] for k in keys)):
        variables = dict(task.get("vars", {}))
        for key, value in zip(keys, combo, strict=True):
            if isinstance(value, dict):  # {"id": "banana", "text": "banana"}
                variables[key] = value["id"]
                variables[f"{key}_text"] = value.get("text", value["id"].replace("_", " "))
                variables[f"{key}_short"] = value.get("short", short_name(value["id"]))
            else:
                variables[key] = value
                variables.setdefault(f"{key}_text", str(value).replace("_", " "))
                variables.setdefault(f"{key}_short", short_name(str(value)))
        out.append(variables)
    return out


def specs_from_yaml(path: str | Path) -> list[SceneSpec]:
    data = yaml.safe_load(Path(path).read_text())
    defaults = data.get("defaults", {})
    families = data["families"]
    specs: list[SceneSpec] = []
    for task in data["tasks"]:
        family = {**defaults, **families[task["family"]], **task.get("overrides", {})}
        for variables in _expand(task):
            variables.setdefault("family", task["family"])
            name = _fmt(task.get("name", family.get("name", "{family}")), variables)
            fields = {
                "task_name": name,
                "instruction": _fmt(family["instruction"], variables),
                "arena_env": _fmt(family["arena_env"], variables),
                "arena_args": tuple(_fmt(family.get("arena_args", []), variables)),
                "goals": tuple(Goal(**g) for g in _fmt(family["goals"], variables)),
                "distractors": tuple(_fmt(family.get("distractors", []), variables)),
                "split": task["split"],
                "level": int(task.get("level", family.get("level", 1))),
                "metadata": {"family": task["family"], "eval_axis": task.get("eval_axis"), "vars": variables},
            }
            for key in ("success", "embodiment", "scene", "max_tool_calls", "max_env_steps", "control_hz",
                        "object_xy_jitter", "object_yaw_jitter", "dest_radius", "lift_height", "seed_range"):
                if key in family:
                    fields[key] = tuple(family[key]) if isinstance(family[key], list) else family[key]
            specs.append(SceneSpec(**fields))
    names = [s.task_name for s in specs]
    dupes = {n for n in names if names.count(n) > 1}
    assert not dupes, f"duplicate task names: {sorted(dupes)}"
    return specs


def object_scene_pairs(spec: SceneSpec) -> set[tuple[str, str]]:
    objects = {g.object for g in spec.goals} | set(spec.distractors)
    return {(spec.scene or spec.arena_env, o) for o in objects}


def check_split(specs: list[SceneSpec]) -> None:
    """Train and eval must not share an (Arena scene, object) pair."""
    train = set().union(*(object_scene_pairs(s) for s in specs if s.split == "train"))
    evals = set().union(*(object_scene_pairs(s) for s in specs if s.split == "eval"))
    overlap = train & evals
    assert not overlap, f"train/eval share object-scene pairs: {sorted(overlap)}"


def _render(template: str, mapping: dict[str, Any]) -> str:
    return Template((TEMPLATES / template).read_text()).substitute(mapping)


def write_task(spec: SceneSpec, out: Path, image: str) -> Path:
    task_dir = out / spec.task_name
    if task_dir.exists():
        shutil.rmtree(task_dir)
    for sub in ("environment", "solution", "tests"):
        (task_dir / sub).mkdir(parents=True)
    harbor_seed = spec.seed_range[0]
    spec = replace(spec, metadata={**spec.metadata, "harbor_seed": harbor_seed})
    mapping = {
        "task_name": spec.task_name,
        "instruction": spec.instruction,
        "max_tool_calls": spec.max_tool_calls,
        "arena_env": spec.arena_env,
        "split": spec.split,
        "level": spec.level,
        "seed_lo": spec.seed_range[0],
        "seed_hi": spec.seed_range[1],
        "harbor_seed": harbor_seed,
        "image": image,
    }
    (task_dir / "instruction.md").write_text(_render("instruction.md", mapping))
    (task_dir / "task.toml").write_text(_render("task.toml", mapping))
    (task_dir / "environment" / "Dockerfile").write_text(_render("Dockerfile", mapping))
    (task_dir / "environment" / "scene.json").write_text(spec.to_json())
    for name, sub in (("solve.sh", "solution"), ("test.sh", "tests")):
        path = task_dir / sub / name
        path.write_text(_render(name, mapping))
        path.chmod(0o755)
    return task_dir


def generate(spec_path: str | Path, out: str | Path, image: str, min_train: int = 24, min_eval: int = 12) -> list[Path]:
    specs = specs_from_yaml(spec_path)
    check_split(specs)
    n_train = sum(s.split == "train" for s in specs)
    n_eval = sum(s.split == "eval" for s in specs)
    assert n_train >= min_train and n_eval >= min_eval, f"need >= {min_train}/{min_eval} train/eval tasks, got {n_train}/{n_eval}"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = [write_task(s, out, image) for s in specs]
    index = [{"task": s.task_name, "split": s.split, "level": s.level, "arena_env": s.arena_env} for s in specs]
    (out / "index.json").write_text(json.dumps(index, indent=2))
    return dirs
