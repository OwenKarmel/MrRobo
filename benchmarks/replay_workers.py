"""Replay recorded GRPO groups with the same per-worker scene order on a single simulation GPU."""

import argparse
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np

from mrrobo.config import load_config
from mrrobo.train.sim_mps import controller


def recordings(root, width):
    """Fail before launching Isaac if an attempt or its worker assignment is missing."""
    by_group = defaultdict(list)
    names = set()
    for path in sorted((root / "episodes").glob("*/episode.json")):
        episode = json.loads(path.read_text())
        job = episode["job"]
        key, group = job["job_id"], job["group_id"]
        if not all(re.fullmatch(r"[\w-]+", x) for x in (key, group)) or key in names:
            raise ValueError(f"Unexpected or repeated job IDs in {path}")
        names.add(key)
        calls = len(episode["turns"])
        wire = path.with_name("responses.jsonl")
        if not calls or not wire.is_file() or len(wire.read_text().splitlines()) != calls:
            raise ValueError(f"Missing or incomplete recorded responses in {path.parent}")
        by_group[group].append((key, calls, episode["outcome"]))
    orders = []
    for log in sorted((root / "workers").glob("g*w*.log")):
        groups = re.findall(r" group=(\S+) attempts=", log.read_text(errors="replace"))
        if groups:
            orders.append(groups)
    flat = [g for groups in orders for g in groups]
    if not orders or set(flat) != set(by_group) or len(flat) != len(by_group):
        raise ValueError("Need one completed worker assignment per recorded group")
    if any(len(jobs) != width for jobs in by_group.values()):
        raise ValueError(f"Need exactly {width} recorded attempts in every group")
    return orders, by_group


def inspect(run, orders, by_group, *, link=False):
    """Compare each full outcome and the number of model calls to the live episode."""
    changes = {}
    commands = calls = ticks = 0
    for i, order in enumerate(orders):
        worker = run / f"w{i}"
        for group in order:
            results = json.loads((worker / f"{group}.json").read_text())
            for (name, count, original), result in zip(by_group[group], results, strict=True):
                src = worker / f"{name}.npz"
                with np.load(src, allow_pickle=False) as trace:
                    steps = len(trace["actions"])
                    n = int(trace["calls"])
                    substeps = trace["substep_joint_pos"].shape
                    if steps != result["env_steps"] or not steps or substeps[:3] != (steps, 1, 8):
                        raise ValueError(f"Incomplete time series in {src}")
                    if str(trace["status"]) != result["status"] or bool(trace["success"]) != result["outcome"]["success"]:
                        raise ValueError(f"Replay summary does not match {src}")
                if result["outcome"] != original or count != n:
                    changes[name] = dict(original=original, replay=result["outcome"], calls=[count, n])
                commands += steps
                calls += n
                ticks += steps * 8
                if link:
                    (run / src.name).symlink_to(src.relative_to(run))
    return dict(episodes=sum(map(len, by_group.values())), commands=commands, calls=calls, ticks=ticks, changes=changes)


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_workers(args, cfg, orders, logs):
    sim = cfg.workers
    use_mps = sim.sim_mps if args.mps is None else args.mps
    settings = {"CUDA_VISIBLE_DEVICES": str(args.gpu), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    pool = controller(args.gpu, logs) if use_mps else nullcontext(settings)
    start = time.monotonic()
    verified = set()
    with pool as devices, ExitStack() as stack:
        env = {**os.environ, **devices}
        prefix = [args.worker_python]
        extra = ["--replay-construction"]
        if args.mode == "rollout":
            env.update(ISAAC_PHYSX_BACKEND="batched", EHSBENCH_PREFILL_LAYOUTS="0")
            prefix += ["-m", "isaac_sim_accelerator", args.worker_python, "-u", "-m", "isaac_sim_accelerator.lab"]
            extra = ["--compact-pairs"] if sim.compact_pairs else []
        processes = []
        for i, groups in enumerate(orders):
            log = stack.enter_context((logs / f"w{i}.log").open("wb"))
            cmd = [
                *prefix, str(Path(__file__).with_name("policy_replay.py")), args.mode,
                "--input", str(args.input), "--out", str(args.out / f"w{i}"), "--groups", *groups,
                "--width", str(sim.rollout_lanes), "--limit-to-recording", "--substeps", *extra,
            ]
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            stack.callback(stop, proc)
            processes.append(proc)
        while True:
            if use_mps and len(verified) < len(processes):
                # The control pipe starts before the first CUDA context.
                # A server may not have registered its first client yet.
                clients = subprocess.run(
                    ["nvidia-cuda-mps-control"], input="get_device_client_list\n", text=True,
                    capture_output=True, env=env, timeout=5,
                )
                pids = set(map(int, re.findall(r"(?<!\d)(\d+)\.", clients.stdout))) if not clients.returncode else set()
                verified.update(i for i, proc in enumerate(processes) if proc.pid in pids)
            for i, proc in enumerate(processes):
                if proc.poll() not in (0, None):
                    raise RuntimeError(f"Worker {i} exited with {proc.returncode}. See {logs / f'w{i}.log'}")
            if all(proc.returncode == 0 for proc in processes):
                break
            time.sleep(1)
    if use_mps and len(verified) != len(processes):
        raise RuntimeError(f"Only verified MPS clients for workers {sorted(verified)}")
    for path in logs.glob("w*.log"):
        if b"PxGpuDynamicsMemoryConfig::foundLostAggregatePairsCapacity" in path.read_bytes():
            raise RuntimeError(f"PhysX aggregate pair overflow in {path}")
    return dict(wall_s=time.monotonic() - start, mps=use_mps, verified_mps_workers=sorted(verified))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stock", "rollout"))
    parser.add_argument("--input", type=Path, required=True, help="grpo_rollouts.py run with --record-responses")
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--worker-python", required=True, help="Python executable in the Isaac Lab environment")
    parser.add_argument("--gpu", type=int, required=True, help="physical simulation GPU in PCI order")
    parser.add_argument("--mps", action=argparse.BooleanOptionalAction, help="override the recorded MPS setting")
    args = parser.parse_args()
    cfg = load_config(args.input / "config.yaml")
    if args.gpu < 0 or cfg.workers.rollout_lanes < 2 or sum(v > 0 for v in cfg.workers.per_gpu.values()) != 1:
        parser.error("Expected one simulation GPU and a recorded vector rollout")
    orders, by_group = recordings(args.input, cfg.workers.rollout_lanes)
    args.out.mkdir(parents=True, exist_ok=False)
    logs = args.out / "logs"
    logs.mkdir()
    clock = run_workers(args, cfg, orders, logs)
    results = inspect(args.out, orders, by_group, link=True)
    report = dict(mode=args.mode, source=str(args.input), orders=orders, **clock, **results)
    (args.out / "timing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Elapsed", clock["wall_s"], "s for", results["commands"], "commands,", results["ticks"], "physics ticks")
    if results["changes"]:
        raise SystemExit(f"Outcomes or call counts differ from the live run. See {args.out / 'timing.json'}")


if __name__ == "__main__":
    main()
