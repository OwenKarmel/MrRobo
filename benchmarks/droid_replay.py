"""Record real Inspect teacher actions in stock Isaac Sim. Replay through grouped DROID workers.

All GPU runs use the Arena Python environment. No model or external API is needed.
The initial frame and each step include actual joint, rigid-body, contact and reward data.
An Arena terminal step returns post-reset poses. Compare the resulting grades and outcomes.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

from mrrobo.embodiments import geometry as geo
from mrrobo.embodiments.embodiment import ArenaEmbodiment
from mrrobo.embodiments.group import GroupSim, Lane
from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.tasks.inspect_task import build_task
from mrrobo.train.worker import episode_view, make_agent


def teacher_reply(request):
    """Echo the scripted tool call back through the real agent's parser and motion planner."""
    from mrrobo.train.teacher import TEACHER_FIELD

    call = json.loads(request.content)[TEACHER_FIELD]
    fn = {"name": call["name"], "arguments": json.dumps(call["arguments"])}
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"type": "function", "id": "call_replay", "function": fn}],
    }
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-replay",
            "created": 1,
            "object": "chat.completion",
            "model": "mrrobo",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
        },
    )


def state(sim, results):
    scene = sim._scene()
    robot = scene["robot"].data
    origin = geo.to_np(scene.env_origins)
    data = {
        "joint_pos": geo.to_np(robot.joint_pos),
        "joint_vel": geo.to_np(robot.joint_vel),
        "end": np.array(
            [
                0 if r is None or not (r.terminated or r.truncated) else (1 if r.info["success"] else -1)
                for r in results
            ]
        ),
    }
    for name, obj in scene.rigid_objects.items():
        data["pos_" + name] = geo.to_np(obj.data.root_pos_w) - origin
        data["quat_" + name] = geo.to_np(obj.data.root_quat_w)
        data["vel_" + name] = geo.to_np(obj.data.root_lin_vel_w)
        data["ang_" + name] = geo.to_np(obj.data.root_ang_vel_w)
    for name, sensor in scene.sensors.items():
        if "contact" in name:
            data["force_" + name] = geo.to_np(sensor.data.net_forces_w)
    if results[0] is not None:
        for group in ("subtasks", "progress"):
            for key in results[0].info[group]:
                data[group + "_" + key] = np.array([r.info[group][key] for r in results])
    return {k: v.copy() for k, v in data.items()}


def save(path, actions, samples, frames, **meta):
    arrays = {k: np.stack([s[k] for s in samples]) for k in samples[0]}
    for key in samples[1].keys() - samples[0].keys():
        arrays[key] = np.stack([s[key] for s in samples[1:]])
    if frames:
        arrays["frame_steps"] = np.array(sorted(frames))
        for key in frames[0]:
            arrays["rgb_" + key] = np.stack([frames[i][key] for i in sorted(frames)])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, actions=np.stack(actions), **arrays, **meta)
    print("TRACE", path, len(actions), meta, flush=True)


class Reference(ArenaEmbodiment):
    def reset(self, scene, *, seed=None):
        self.actions, self.samples, self.frames = [], [], {}
        self.trial_seed = seed
        obs = super().reset(scene, seed=seed)
        self.samples.append(state(self, [None]))
        return obs

    def step(self, action):
        self.actions.append(np.array(action.data, copy=True))
        result = super().step(action)
        self.samples.append(state(self, [result]))
        return result

    def _read_cameras(self):
        images = super()._read_cameras()
        self.frames[self._trial.steps] = {k: v[None] for k, v in images.items()}
        return images


def record(sim, spec, seed, out, view):
    from inspect_robots import eval as inspect_eval

    from mrrobo.reward import outcomes_from_eval_log

    task = build_task(spec, [seed])
    policy = make_agent(
        "http://127.0.0.1", f"trace-{seed}", {"teacher": True, "max_tool_calls": spec.max_tool_calls}, spec
    )
    policy.transport.inner.close()
    policy.transport.inner = httpx.MockTransport(teacher_reply)
    sim.set_scene(spec)
    sim.privileged = True
    sim.view = episode_view(view, spec.task_name, seed)
    start = time.perf_counter()
    logs = inspect_eval(
        task,
        policy,
        sim,
        seed=seed,
        log_dir=str(out.parent / "inspect"),
        store_frames=False,
        store_actions=False,
        store_records=False,
    )
    outcome = outcomes_from_eval_log(logs[0])[0]
    if outcome.status != "scored" or not sim.actions or not policy.transport.clean:
        raise RuntimeError(f"Cannot use teacher episode: {outcome}")
    save(
        out,
        sim.actions,
        sim.samples,
        sim.frames,
        seed=seed,
        trial_seed=sim.trial_seed,
        view=view,
        seconds=time.perf_counter() - start,
        success=outcome.success,
    )


class StockLane(Lane):
    _box_r = ArenaEmbodiment._box_r
    _destination_pos_r = ArenaEmbodiment._destination_pos_r


def construction_args(parser):
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--capture-construction", action="store_true", help="save Arena's initial placement for replay")
    choices.add_argument(
        "--replay-construction", action="store_true",
        help="repeat the stock solve and substitute only the recorded initial draw",
    )


def _repeat_draw(sim, builder):
    """Run the full stock solver and control the otherwise unseeded initial draw."""
    from dataclasses import replace
    from unittest.mock import patch

    from isaaclab_arena.environments import relation_solver_interface as interface

    from mrrobo.embodiments.group_layout import construction_pose

    class RepeatPool(interface.PooledObjectPlacer):
        first = True

        def sample_with_replacement(self, count):
            draws = super().sample_with_replacement(count)
            if not self.first:
                return draws
            self.first = False
            assets = {a.name: a for a in self.objects}
            row = construction_pose(sim.spec, assets, self.num_envs)
            if count != 1 or row is None or not draws[0].success:
                raise ValueError(f"Cannot replay a stock construction draw for {sim.spec.task_name}")
            return [
                replace(
                    draws[0],
                    positions={assets[n]: tuple(xyz) for n, xyz in row["positions"].items()},
                    orientations={assets[n]: yaw for n, yaw in row["orientations"].items()},
                )
            ]

    with patch.object(interface, "PooledObjectPlacer", RepeatPool):
        return ArenaEmbodiment._build_env_cfg(sim, builder)


class StockGroup(GroupSim):
    """Same vector reset and acts. Original Lab control, Fabric and Gym camera paths."""

    lane_type = StockLane

    def _ensure_app(self):
        ArenaEmbodiment._ensure_app(self)

    capture_construction = False
    replay_construction = False

    def _build_env_cfg(self, builder):
        if self.replay_construction:
            return _repeat_draw(self, builder)
        if not self.capture_construction:
            return ArenaEmbodiment._build_env_cfg(self, builder)
        from mrrobo.embodiments.group_layout import cached_construction

        with cached_construction(self.spec, require_fresh=True):
            return ArenaEmbodiment._build_env_cfg(self, builder)

    def _configure_env(self, env_cfg):
        self._layout_template = None
        self._nominal_view = None

    def _prepare_controls(self, sim):
        pass


class CheckedGroup(GroupSim):
    """Compare complete joint command buffers before each post-settle physics substep."""

    def _prepare_controls(self, sim):
        super()._prepare_controls(sim)
        self._checking = False

    def _settle_group(self, indices, first):
        import warp as wp
        from isaac_sim_accelerator.control import PoseGraph

        super()._settle_group(indices, first)
        if self._checking:
            return
        self._checking = True
        sim = self._env.unwrapped
        graphs = [
            term.apply_actions
            for term in sim.action_manager._terms.values()
            if isinstance(term.apply_actions, PoseGraph)
        ]
        if len(graphs) != 1:
            raise RuntimeError("Expected exactly one active IK graph")
        graph = graphs[0]
        self.checked = 0
        self.max_command_error = 0.0

        def check():
            graph()
            if graph.disabled:
                raise RuntimeError("IK graph fell back to stock")
            buf = graph.targets._collection._joint_pos_target
            accelerated = wp.to_torch(buf).clone()
            graph.original()
            reference = wp.to_torch(graph.targets._collection._joint_pos_target)
            error = (accelerated - reference).abs().max().item()
            if not np.isfinite(error):
                raise RuntimeError("Nonfinite command")
            self.checked += len(accelerated)
            self.max_command_error = max(self.max_command_error, error)

        graph.term.apply_actions = check


@contextmanager
def sample_substeps(sim, enabled):
    """Optionally sample immediately after every Lab scene update, before terminal resets."""
    extra = {}
    if not enabled:
        yield extra
        return
    env = sim._env.unwrapped
    if env._physics_handles_decimation or env.cfg.decimation != 8 or not np.isclose(env.physics_dt, 1 / 120):
        raise RuntimeError("Expected DROID control at 15 Hz with eight individual 120 Hz substeps")
    original = env.scene.update
    snapshots = []

    def capture(dt):
        result = original(dt=dt)
        if dt != env.physics_dt:
            raise RuntimeError(f"Unexpected scene update dt={dt}")
        snapshots.append(state(sim, [None] * sim._num_envs))
        return result

    with patch.object(env.scene, "update", capture):
        yield extra
    if len(snapshots) != env.cfg.decimation:
        raise RuntimeError(f"Expected exactly eight scene updates, saw {len(snapshots)}")
    for key in snapshots[0].keys() - {"end"}:
        extra[f"substep_{key}"] = np.stack([s[key] for s in snapshots], axis=1)


def save_latency(out, task, times, elapsed):
    """Keep the step timer separate from synchronous post-step trace reads and image copies."""
    if not times or elapsed <= 0 or not np.isfinite(times).all() or min(times) < 0:
        raise ValueError("Expected a nonempty, finite step timing series")
    median, p95, p99 = np.percentile(times, (50, 95, 99))
    summary = {
        "task": task,
        "counts": len(times),
        "step_ms": times,
        "replay_s": elapsed,
        "mean_ms": float(np.mean(times)),
        "median_ms": float(median),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "max_ms": max(times),
        "target_hz": 15,
        "in_budget": sum(ms <= 1000 / 15 for ms in times),
        "rate": len(times) / elapsed,
        "realtime_ratio": len(times) / elapsed / 15,
    }
    with out.with_suffix(".latency.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"LATENCY {task} p50 {median:.2f} ms, p95 {p95:.2f} ms, replay {summary['rate']:.2f} Hz", flush=True)


def replay(sim, spec, path, out, profile, tail, substeps=False, *, step_latency=False):
    from inspect_robots import Action

    trace = np.load(path, allow_pickle=False)
    seed, trial = int(trace["seed"]), int(trace["trial_seed"])
    scene = build_task(spec, [seed]).scenes[0]
    width = sim._num_envs
    sim.bind(spec, width, None)
    for lane in sim.lanes:
        lane.view = episode_view(str(trace["view"]), spec.task_name, seed)
    sim.reset({i: (scene, trial) for i in range(width)})
    frames = {}
    steps = set(trace["frame_steps"].tolist())
    samples = [state(sim, [None] * width)]
    actions = trace["actions"]
    if tail and trace["end"][-1, 0] == 1:
        # A small timing change should be distinguishable from a missed grasp.
        # Report the exact terminal step even if success occurs during this extension.
        actions = np.concatenate((actions, np.repeat(actions[-1:], tail, axis=0)))
    active = set(range(width))
    results = [None] * width
    times = []
    t = time.perf_counter()
    profiling = False
    for step, action in enumerate(actions):
        if profile and step == profile[0]:
            sim._torch.cuda.cudart().cudaProfilerStart()
            profiling = True
        if profiling and step == profile[1]:
            sim._torch.cuda.cudart().cudaProfilerStop()
            profiling = False
        if step in steps:
            sim.image(0)
            frames[step] = sim.frames
        # Keep each finished lane's last grade in the fixed-width trace.
        with sample_substeps(sim, substeps) as extra:
            batch = dict.fromkeys(active, Action(data=action))
            if step_latency:
                begin = time.perf_counter_ns()
            replies = sim.step(batch)
            if step_latency:
                times.append((time.perf_counter_ns() - begin) / 1e6)
        for i, result in replies.items():
            results[i] = result
        samples.append({**state(sim, results), **extra})
        active.difference_update(i for i, r in replies.items() if r.terminated or r.truncated)
        if not active:
            break
    if profiling:
        sim._torch.cuda.cudart().cudaProfilerStop()
    elapsed = time.perf_counter() - t
    if isinstance(sim, CheckedGroup):
        print("IK commands checked", sim.checked, "max absolute error", sim.max_command_error, flush=True)
        if not sim.checked or sim.max_command_error:
            raise AssertionError("IK command mismatch")
    save(
        out,
        actions[: len(samples) - 1],
        samples,
        frames,
        seed=seed,
        trial_seed=trial,
        seconds=elapsed,
        sim_s=sim.sim_s,
        state_s=sim.state_s,
        render_s=sim.render_s,
        reset_s=sim.reset_s,
    )
    if step_latency:
        save_latency(out, spec.task_name, times, elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["record", "stock", "rollout"])
    parser.add_argument("--tasks", nargs="+", default=["banana_in_bowl"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[100])
    parser.add_argument("--view", choices=["nominal", "mixed", "random"], default="mixed")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--compact-pairs", action="store_true")
    construction_args(parser)
    parser.add_argument("--substeps", action="store_true", help="read every 120 Hz physics state during replay")
    parser.add_argument(
        "--step-latency", action="store_true", help="time single-robot steps with normal Gym camera observations"
    )
    parser.add_argument(
        "--profile",
        type=int,
        nargs=2,
        metavar=("START", "STOP"),
        help="wrap this range of replay steps in CUDA profiler start/stop",
    )
    parser.add_argument(
        "--check-control",
        action="store_true",
        help="require identical stock and accelerated joint commands during policy steps",
    )
    parser.add_argument(
        "--tail", type=int, default=0, help="repeat last target after a stock success for this many steps"
    )
    args = parser.parse_args()
    if args.compact_pairs and (args.mode != "rollout" or args.width != 8):
        parser.error("--compact-pairs requires an eight-lane rollout")
    if args.profile and not 0 <= args.profile[0] < args.profile[1]:
        parser.error("profile range should be nonempty and nonnegative")
    if args.check_control and args.mode != "rollout":
        parser.error("--check-control requires rollout")
    if (args.capture_construction or args.replay_construction) and args.mode != "stock":
        parser.error("Construction draw options require stock")
    if args.substeps and args.mode == "record":
        parser.error("--substeps applies to stock and rollout replays")
    if args.step_latency and (args.mode != "stock" or args.width != 1 or args.substeps or args.profile):
        parser.error("--step-latency requires stock --width 1 without --substeps or --profile")
    if args.tail < 0 or args.width < 1:
        parser.error("width must be positive and tail cannot be negative")
    root = Path("harbor/droid")
    first = root / args.tasks[0]
    if args.mode == "record":
        sim = Reference(first)
    else:
        if not args.input:
            parser.error("supply --input pointing to the stock recordings")
        cls = StockGroup if args.mode == "stock" else CheckedGroup if args.check_control else GroupSim
        sim = cls(first, args.width, compact_pairs=args.compact_pairs)
        sim.capture_construction = args.capture_construction
        sim.replay_construction = args.replay_construction
    try:
        for task in args.tasks:
            spec = SceneSpec.load(root / task)
            for seed in args.seeds:
                name = f"{task}-{seed}.npz"
                out = args.out / name
                if out.exists():
                    raise FileExistsError(out)
                if args.mode == "record":
                    record(sim, spec, seed, out, args.view)
                else:
                    replay(
                        sim, spec, args.input / name, out, args.profile, args.tail, args.substeps,
                        step_latency=args.step_latency,
                    )
    except BaseException:
        # Some Kit releases exit directly from app.close(). Preserve the original failure in logs.
        import traceback

        traceback.print_exc()
        raise
    finally:
        sim.close()


if __name__ == "__main__":
    main()
