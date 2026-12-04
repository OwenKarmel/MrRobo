"""One scripted-oracle episode inside a Harbor task container: the DROID tasks' reference solution.

Harbor's ``oracle`` agent runs each task's ``solution/solve.sh``, which runs this module. The
episode is :class:`~mrrobo.embodiments.oracle.OraclePolicy` on the privileged agent embodiment,
through the same ``move_to`` action space and tool-call budget the LLM agent gets, with camera
frames kept. The outcome goes to ``<out>/result.json`` for the task's verifier, the same file
``mrrobo.harbor.episode`` writes for the LLM agent::

    python -m mrrobo.harbor.oracle_episode --task-dir /task --seed 0 --out /logs/agent/mrrobo

It also writes ``<out>/agent_view.jsonl``: each oracle move as the LLM-agent tool call that
commands the same target (``move_to`` naming the dimensions that change, ``sleep`` for a pure
hold, ``done`` at the end), with the returns an agent would get. Those returns are built by the
agent's own code: the tool's result note, and the next observation message
(``inspect_robots_agent``'s observation text, with the held setpoint from a bound ``ToolAdapter``
and the agent's motion/sleep narration). The camera images in each observation are the stored
frames at the event's ``t`` (the rollout step, which is the frame index). The ``note`` arguments
are fixed phrases for each oracle step, standing in for what an LLM would write.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mrrobo.embodiments.oracle import OraclePolicy
from mrrobo.embodiments.scene_spec import ACTION_LABELS, SceneSpec

MAX_SPEED_FRAC = 0.3
"""The LLM agent's ``max_speed_frac`` in the Harbor runs (it only changes the bounds text here)."""

NOTES = {
    "rise": "The hand is low; rise to a safe height before heading for the {obj}.",
    "above the grasp": "Move above the {obj} and turn the fingers across it.",
    "descend": "Lower the open gripper around the {obj}.",
    "close": "The fingers are around the {obj}; close the gripper.",
    "lift": "Lift the {obj} off the table.",
    "back off": "The {obj} did not come up with the gripper; back off and try again.",
    "hold": "Hold the {obj} up.",
    "let it settle": "The {obj} is swinging in the grasp; wait for it to settle.",
    "put down": "The {obj} hangs too low to carry; put it back down to grasp it again.",
    "rise to carry height": "Raise the {obj} high enough to clear everything on the way.",
    "carry": "Carry the {obj} over the {dest}.",
    "lower": "Lower the {obj} into the {dest}.",
    "open": "Release the {obj}.",
    "retreat": "Move the hand up and away from the {dest}.",
    "wait for the tracker": "The {obj} is in the {dest}; wait for it to come to rest.",
    "wait for the success check": "All objects are placed; hold still.",
}
"""The ``note`` argument of each logged call, by oracle step."""


class AgentViewOracle(OraclePolicy):
    """:class:`OraclePolicy` that logs each move as the equivalent agent tool call and its returns.

    The motion is exactly the oracle's; only the log is added."""

    def __init__(self, spec: SceneSpec, info, log_path: Path):
        from inspect_robots.policy_adapter import ToolAdapter

        super().__init__(spec)
        self.adapter = ToolAdapter(max_speed_frac=MAX_SPEED_FRAC)
        self.adapter.bind(info)
        self.state_labels = self.adapter.control.state_labels()
        self.log = log_path.open("w")
        self.goal = None
        self.wp = None

    def reset(self, scene) -> None:
        super().reset(scene)
        self.t = 0  # rollout step = index of the frame stored with the next observation
        self.pending = None
        self.prev_target = None
        self.started = None
        if hasattr(self, "adapter"):
            self.adapter.start_trial()

    def _emit(self, **event) -> None:
        self.log.write(json.dumps(event) + "\n")
        self.log.flush()

    def _run(self):
        for wp in super()._run():
            self.wp = wp
            yield wp

    def _pick_place(self, index, goal):
        self.goal = goal
        yield from super()._pick_place(index, goal)

    def act(self, observation):
        from inspect_robots_agent.policy import (
            LLMAgentPolicy,
            _observation_content,
            _PendingMotion,
            _PendingSleep,
            _sleep_narration,
            _thermal_status,
        )

        if self.started is None:
            self.started = time.monotonic()
        # The observation message the agent would receive now, narrating the previous call.
        narration = None
        if isinstance(self.pending, _PendingMotion):
            narration = LLMAgentPolicy._motion_narration(
                SimpleNamespace(_adapter=self.adapter), self.pending, observation, with_frames=False)
        elif isinstance(self.pending, _PendingSleep):
            narration = _sleep_narration(self.pending, _thermal_status(observation), observation)
        content = _observation_content(
            observation, self.state_labels, max_steps=self.spec.max_env_steps, narration=narration,
            setpoint_lines=self.adapter.control.setpoint_lines(observation),
            wall_s=time.monotonic() - self.started)
        self._emit(t=self.t, kind="observation", text=content[0]["text"],
                   images=[f"camera {name!r}" for name in observation.images])

        # The oracle's next move, as a tool call.
        self.wp = None
        chunk = super().act(observation)
        step = observation.extra.get("env_step")
        if chunk.terminal is not None:
            summary = chunk.terminal.detail or chunk.terminal.reason
            self._emit(t=self.t, kind="call", name="done", arguments={"summary": summary},
                       result=f"done: {summary}")
            return chunk
        n = len(chunk.actions)
        target = np.asarray(chunk.actions[-1].data, dtype=np.float64)
        start = (self.prev_target if self.prev_target is not None
                 else np.asarray(observation.state["eef_state"], dtype=np.float64))
        moved = np.abs(target - start)
        obj = self.goal.object if self.goal else "object"
        dest = (self.goal.destination or "destination") if self.goal else "destination"
        label = self.wp.label if self.wp else ""
        note = NOTES.get(label, label).format(obj=obj.replace("_", " "), dest=dest.replace("_", " "))
        if bool(np.all(moved < 1e-4)):  # a pure hold
            seconds = round(n / self.spec.control_hz, 1)
            name, args = "sleep", {"seconds": seconds, "note": note}
            result = f"sleeping {seconds:g} s ({n} steps) holding the current setpoint"
            self.pending = _PendingSleep(seconds=seconds, before=_thermal_status(observation),
                                         issued_step=step, steps=n)
        else:
            targets = {lab: round(float(v), 4) for lab, v, d in zip(ACTION_LABELS, target, moved)
                       if d >= 1e-4 or self.prev_target is None}
            name, args = "move_to", {"targets": targets, "note": note}
            result = f"executing move_to over {n} steps ({n / self.spec.control_hz:.1f}s)"
            self.pending = _PendingMotion(issued_step=step, chunk_len=n, target=target)
        self._emit(t=self.t, kind="call", name=name, arguments=args, result=result, steps=n, label=label)
        self.adapter.control.track(chunk, observation)  # the setpoint the next message reports
        self.prev_target = target
        self.t += n
        return chunk


def main(argv: list[str] | None = None) -> int:
    from inspect_robots import eval as inspect_eval

    from mrrobo.embodiments.embodiment import ArenaEmbodiment
    from mrrobo.reward import outcomes_from_eval_log
    from mrrobo.tasks.inspect_task import build_task

    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", default="/task")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", default="/logs/agent/mrrobo")
    parser.add_argument("--log-dir", default="/logs/agent/inspect", help="inspect-robots logs and frames")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = SceneSpec.load(Path(args.task_dir))
    embodiment = ArenaEmbodiment(spec, privileged=True)
    result: dict = {"status": "missing", "seed": args.seed}
    try:
        policy = AgentViewOracle(spec, embodiment.info, out / "agent_view.jsonl")
        logs = inspect_eval(build_task(spec, [args.seed]), policy, embodiment,
                            log_dir=args.log_dir, seed=args.seed, store_frames=True)
        outcomes = outcomes_from_eval_log(logs[0])
        if outcomes:
            result.update(status=outcomes[0].status, outcome=outcomes[0].to_json())
    finally:
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print("RESULT " + json.dumps(result), flush=True)
        embodiment.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
