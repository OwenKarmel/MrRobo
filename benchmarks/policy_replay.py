"""Replay distinct policy attempts in the same scene with their real Inspect motion planners.

Supply a GRPO benchmark with recorded responses or full wire logs. Replace only the
policy's HTTP transport. Run in the Isaac environment. Compare the resulting per-lane traces
with compare_replays.py, including the original episode lengths and camera requests.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

from benchmarks.droid_replay import (
    StockGroup,
    construction_args,
    sample_substeps,
    save,
    state,
)
from mrrobo.embodiments.group import GroupSim
from mrrobo.train import worker
from mrrobo.train.group_worker import run_group


class Record:
    """Copy data on the Kit thread. A lane stops contributing as soon as its policy returns."""

    substeps = False

    def reset(self, requests):
        result = super().reset(requests)
        self.seeds = {i: seed for i, (_, seed) in requests.items()}
        self.frames_by_lane = {i: {} for i in requests}
        self.samples = {i: [] for i in requests}
        self.actions = {i: [] for i in requests}
        self.record({i: None for i in requests})
        return result

    def step(self, requests):
        for i, action in requests.items():
            self.actions[i].append(np.array(action, copy=True))
        with sample_substeps(self, self.substeps) as extra:
            results = super().step(requests)
        self.record(results, extra)
        return results

    def record(self, results, extra=None):
        all_lanes = state(self, [None] * self._num_envs)
        if extra:
            all_lanes.update(extra)
        for i, result in results.items():
            sample = {k: v[i : i + 1] for k, v in all_lanes.items()}
            if result is not None:
                if result.terminated or result.truncated:
                    sample["end"][0] = 1 if result.info["success"] else -1
                for group in ("progress", "subtasks"):
                    for key, value in result.info[group].items():
                        sample[f"{group}_{key}"] = np.array([value])
            self.samples[i].append(sample)

    def image(self, i):
        images = super().image(i)
        self.frames_by_lane[i][len(self.actions[i])] = {k: v[None] for k, v in images.items()}
        return images


class Stock(Record, StockGroup):
    pass


class Rollout(Record, GroupSim):
    pass


def inputs(root, group_id, width, *, limit_to_recording=False):
    jobs, replies = [], {}
    for path in sorted((root / "episodes").glob("*/episode.json")):
        episode = json.loads(path.read_text())
        job = episode["job"]
        if job["group_id"] != group_id:
            continue
        key = job["episode_key"]
        recorded = path.with_name("responses.jsonl")
        if recorded.is_file():
            replies[key] = [json.loads(line) for line in recorded.read_text().splitlines()]
        else:
            files = list((root / "eval_logs" / key.replace("/", "__")).glob("wire/*/*/calls.jsonl"))
            if len(files) != 1:
                raise ValueError(f"Need recorded responses or one complete wire log for {key}")
            replies[key] = [json.loads(line)["response"] for line in files[0].read_text().splitlines()]
        if len(replies[key]) != len(episode["turns"]) or not replies[key]:
            raise ValueError(f"Incomplete or empty wire log for {key}")
        if limit_to_recording:
            # A scalar success may occur later in stock vector physics. Compare
            # the same recorded prefix in both replays, without inventing calls.
            job["agent"]["call_budget"] = len(replies[key])
        jobs.append(job)
    if len(jobs) < width or len({(j["task_dir"], j["seed"]) for j in jobs}) != 1:
        raise ValueError(f"Need at least {width} attempts of one prompt in {group_id}")
    return jobs[:width], replies


def replay(sim, jobs, replies, out):
    factory = worker.make_agent
    calls = defaultdict(int)

    def agent(proxy, key, params, spec):
        policy = factory(proxy, key, params, spec)

        def respond(request):
            i = calls[key]
            calls[key] += 1
            if i >= len(replies[key]):
                raise RuntimeError(f"Exhausted the recorded replies for {key}")
            return httpx.Response(200, json=replies[key][i])

        client = getattr(policy._client, "inner", policy._client)
        client._http._transport = httpx.MockTransport(respond)
        return policy

    start = time.monotonic()
    with patch.object(worker, "make_agent", agent):
        results = run_group(sim, jobs, "http://127.0.0.1", out / "inspect")
    elapsed = time.monotonic() - start
    for i, (job, result) in enumerate(zip(jobs, results, strict=True)):
        key = job["episode_key"]
        if result["status"] == "infra_error" or calls[key] > len(replies[key]) or not sim.actions[i]:
            raise RuntimeError(f"Unusable trajectory for {key}: {result}")
        save(
            out / f"{job['job_id']}.npz",
            sim.actions[i],
            sim.samples[i],
            sim.frames_by_lane[i],
            seed=job["seed"],
            trial_seed=sim.seeds[i],
            seconds=elapsed,
            calls=calls[key],
            status=result["status"],
            success=result["outcome"]["success"],
        )
    print(
        "GROUP",
        jobs[0]["group_id"],
        "useful",
        sim.useful,
        "elapsed",
        elapsed,
        "reset",
        sim.reset_s,
        "physics",
        sim.sim_s,
        "renderer",
        sim.render_s,
        "steps",
        sim.steps,
        flush=True,
    )
    (out / f"{jobs[0]['group_id']}.json").write_text(json.dumps(results, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["stock", "rollout"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", default=["bench0-g0"])
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--compact-pairs", action="store_true")
    construction_args(parser)
    parser.add_argument("--substeps", action="store_true", help="read every 120 Hz physics state during replay")
    parser.add_argument(
        "--limit-to-recording", action="store_true", help="cap each replay at its own recorded number of policy calls"
    )
    args = parser.parse_args()
    if args.compact_pairs and (args.mode != "rollout" or args.width != 8):
        parser.error("--compact-pairs requires an eight-lane rollout")
    if args.width < 1:
        parser.error("positive width required")
    if (args.capture_construction or args.replay_construction) and args.mode != "stock":
        parser.error("Construction draw options require stock")
    args.out.mkdir(parents=True, exist_ok=False)
    sim = None
    try:
        for group in args.groups:
            jobs, replies = inputs(args.input, group, args.width, limit_to_recording=args.limit_to_recording)
            if sim is None:
                cls = Stock if args.mode == "stock" else Rollout
                sim = cls(Path(jobs[0]["task_dir"]), args.width, compact_pairs=args.compact_pairs)
                sim.capture_construction = args.capture_construction
                sim.replay_construction = args.replay_construction
                sim.substeps = args.substeps
            replay(sim, jobs, replies, args.out)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        if sim is not None:
            sim.close()


if __name__ == "__main__":
    main()
