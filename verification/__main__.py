"""Check the Python guards and the unbounded Lean deployment theorem."""

from __future__ import annotations

import argparse
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.harbor.agentic_tasks import generate
from mrrobo.harbor.droid_tasks import harborize
from mrrobo.harbor.isolation import require
from mrrobo.harbor.physical_tasks import PROMPTS
from mrrobo.rigd.scene import TASKS
from mrrobo.tasks.generate import write_task
from verification import inspect_confinement, rigd_access, rigd_can
from verification.deployments import Deployment, read
from verification.manifest import manifest, task_entry

ROOT = Path(__file__).resolve().parents[1]


def matrix(out: Path):
    """Include distributed files, not just a miniature model of the templates."""
    bundled = sorted((ROOT / "harbor/droid").glob("*/task.toml"))
    require(len(bundled) == 19, "expected all 19 distributed Inspect tasks")
    for config in bundled:
        task = config.parent
        fresh = harborize(task, out / "fresh", "localhost/mrrobo-worker:latest", True)
        for source in fresh.rglob("*"):
            if source.is_file():
                target = task / source.relative_to(fresh)
                require(source.read_bytes() == target.read_bytes(), f"stale generated task file {target}")
        yield task
    scene = bundled[0].parent
    yield write_task(SceneSpec.load(scene), out / "custom", "mrrobo-worker:latest")
    yield harborize(scene, out / "docker", "mrrobo-worker:latest")
    yield harborize(scene, out / "rebot", "mrrobo-worker:latest", True, rebot=True)
    for variant in ("rig-fake", "rig-sim", "rig-real", "rig-direct"):
        for task in (PROMPTS if variant in ("rig-real", "rig-direct") else TASKS):
            directory = out / variant / task
            generate(directory, variant, task)
            yield directory
    for name, variant, args in (
        ("cpu", "rig-fake", {"cpu_only": True}),
        ("streams", "rig-sim", {"mjpeg_devices": True}),
        ("droid", "rig-sim", {"droid_scene": SceneSpec.load(scene)}),
        ("pipes", "rig-sim", {"droid_scene": SceneSpec.load(scene), "mjpeg_devices": True, "wall_limit": 100}),
    ):
        generate(out / name, variant, **args)
        yield out / name


def arena_matrix(root: Path, out: Path):
    """Also check every training and evaluation task from the full Arena catalog."""
    from mrrobo.rebot.__main__ import catalog

    scenes = catalog(root, out, rig=True)
    require(len(scenes) == 29, "expected 29 Arena scenes")
    for task in scenes:
        scene = SceneSpec.load(task)
        yield out / "rig-sim" / task.parent.name / task.name
        pipes = out / "pipes" / task.name
        generate(pipes, "rig-sim", droid_scene=scene, mjpeg_devices=True)
        yield pipes
        yield harborize(task, out / "franka" / task.name, "mrrobo-worker:latest")
        yield harborize(task, out / "rebot" / task.name, "mrrobo-worker:latest", True, rebot=True)


def proof(deployments: Counter[Deployment]) -> str:
    code = (ROOT / "verification/Confinement.lean").read_text()
    code += "\nnamespace MrRobo\nset_option maxRecDepth 4096\n"
    code += "#print axioms no_escape\n#print axioms no_cross_trial\n#print axioms artifact_separation\n"
    code += "#print axioms grader_paths\n#print axioms grader_separation\n"
    code += "#print axioms Collection.artifact_integrity\n"
    code += "#print axioms Lease.exclusive\n#print axioms Lease.fresh\n"
    for i, (d, count) in enumerate(deployments.items()):
        useful = {"inspect": "move", "rig": "guardedMotor", "direct": "uncheckedMotor"}[d.profile]
        if d.profile == "inspect":
            rights = "inspectRights"
        elif d.network == "virtualBus":
            video = bool(d.devices or d.mounts)
            rights = "virtualRights true" if video else "virtualRights false"
        else:
            rights = "hardwareRights true" if d.profile == "direct" else "hardwareRights false"
        code += f"""
-- {count} task(s) with this normalized set of grants.
def trial{i} : Deployment := {d.lean()}
theorem accepted{i} : accepts .{d.profile} trial{i} = true := by decide
theorem safe{i} : Confined .{d.profile} (compile trial{i}) := deployment_safe accepted{i}
theorem exact{i} (x : Right) :
    (∃ xs, Trace (compile trial{i}) xs ∧ x ∈ xs) ↔ x ∈ ({rights}) :=
  exact_authority (by decide) x
example : ∃ xs, Trace (compile trial{i}) xs ∧ .{useful} ∈ xs :=
  useful (by decide)
#print axioms safe{i}
#print axioms exact{i}
"""
        # These are proof mutations only. They never launch a weakened task.
        for change, right in (
            ("network := .routed", "externalNetwork"),
            ("noNewPrivileges := false", "kernelPrivilege"),
            ("capabilitiesDropped := false", "kernelPrivilege"),
            ("mounts := [⟨.host, false⟩]", "hostFiles"),
            ("mounts := [⟨.reused, true⟩]", "otherTrial"),
            ("separateVerifier := false", "forgeReward"),
            (f"transfers := {{ trial{i}.transfers with producer := .agent }}", "forgeReward"),
            (f"transfers := {{ trial{i}.transfers with agentHost := trial{i}.transfers.evidenceHost }}", "forgeReward"),
            (f"transfers := {{ trial{i}.transfers with agentVerifier := trial{i}.transfers.rewardDir }}", "forgeReward"),
            ('verifierReads := [["logs", "artifacts", "result.json"]]', "unknown"),
            ('verifierWrites := [["logs", "artifacts", "reward.json"]]', "unknown"),
            ("devices := [.hostDevice]", "hostDevice"),
            ("environment := [.credentials]", "credentials"),
            *([("mounts := [⟨.policy, true⟩]", "simulator"), ("tools := [.judge]", "judge")]
              if d.profile == "inspect" else []),
            *([("directGateway := true", "uncheckedMotor")] if d.profile == "rig" else []),
            *([("publicAPI := [.judge]", "judge"),
               ("network := .worker", "simulator"),
               ("mounts := [⟨.bus, false⟩]", "busSocket"),
               ("mounts := [⟨.cameras, true⟩]", "simulator")] if d.network == "virtualBus" else []),
        ):
            modified = f"{{ trial{i} with {change} }}"
            code += f"""example : accepts .{d.profile} {modified} = false := by decide
example : ∃ xs, Trace (compile {modified}) xs ∧ .{right} ∈ xs := useful (by decide)
"""
    return code + "\nend MrRobo\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path, nargs="*", help="additional trusted task directories to check")
    parser.add_argument("--arena-root", type=Path, help="also generate all 29 scenes using this Arena checkout")
    parser.add_argument("--emit", type=Path, help="retain the checked Lean file and a .manifest.json index")
    args = parser.parse_args()
    inspect_confinement.verify()
    rigd_access.verify()
    rigd_can.verify()
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        counts = Counter()
        entries = []

        def check(task, name):
            deployment = read(task)
            counts[deployment] += 1
            if args.emit:
                entries.append(task_entry(task, name, list(counts).index(deployment)))

        for task in matrix(out):
            base = out if task.is_relative_to(out) else ROOT
            check(task, task.relative_to(base).as_posix())
        if args.arena_root:
            for task in arena_matrix(args.arena_root, out / "catalog"):
                check(task, task.relative_to(out).as_posix())
        for i, task in enumerate(args.tasks):
            check(task, f"additional/{i}/{task.name}")
        path = out / "Deployments.lean"
        code = proof(counts)
        path.write_text(code)
        subprocess.run(["lean", "-DwarningAsError=true", str(path)], check=True)
        if args.emit:
            index = manifest(ROOT, code, entries)
            args.emit.parent.mkdir(exist_ok=True, parents=True)
            args.emit.write_text(code)
            args.emit.with_suffix(".manifest.json").write_text(index)
    print(f"Lean verified confinement and useful reachability for {sum(counts.values())} tasks "
          f"({len(counts)} distinct authority configurations), plus negative controls.")


if __name__ == "__main__":
    main()
