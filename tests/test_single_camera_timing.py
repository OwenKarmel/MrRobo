import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import droid_replay


def test_latency_only_counts_steps_through_terminal_action(monkeypatch, tmp_path):
    task = SimpleNamespace(task_name="test")
    ticks = iter([0, 11_000_000, 20_000_000, 90_000_000])
    wall = iter([0, 0.125])
    monkeypatch.setattr(
        droid_replay, "time",
        SimpleNamespace(perf_counter_ns=lambda: next(ticks), perf_counter=lambda: next(wall)),
    )
    monkeypatch.setattr(droid_replay, "build_task", lambda *args: SimpleNamespace(scenes=[None]))
    monkeypatch.setattr(droid_replay, "episode_view", lambda *args: "nominal")
    monkeypatch.setattr(droid_replay, "state", lambda *args: {"joint": np.zeros(1)})
    calls = []

    def step(batch):
        calls.append(batch[0].data)
        return {0: SimpleNamespace(terminated=len(calls) == 2, truncated=False)}

    sim = SimpleNamespace(
        _num_envs=1, lanes=[SimpleNamespace()], bind=lambda *args: None, reset=lambda *args: None,
        step=step, sim_s=0, state_s=0, render_s=0, reset_s=0,
    )
    path = tmp_path / "input.npz"
    np.savez(path, seed=1, trial_seed=2, view="nominal", frame_steps=[], actions=[1, 2, 3])
    out = tmp_path / "output.npz"
    droid_replay.replay(sim, task, path, out, None, 0, step_latency=True)
    data = json.loads(out.with_suffix(".latency.json").read_text())
    assert calls == [1, 2]
    assert data["step_ms"] == [11, 70]
    assert data["median_ms"] == 40.5 and data["p95_ms"] == pytest.approx(67.05)
    assert data["rate"] == 16 and data["in_budget"] == 1
    with np.load(out, allow_pickle=False) as recorded:
        assert recorded["actions"].tolist() == calls
        assert data["replay_s"] == float(recorded["seconds"])


@pytest.mark.parametrize(
    "args",
    [
        ["stock", "--width", "8"],
        ["rollout", "--width", "1"],
        ["stock", "--width", "1", "--substeps"],
        ["stock", "--width", "1", "--profile", "5", "7"],
        ["record", "--width", "1"],
    ],
)
def test_latency_requires_unprofiled_single_camera(monkeypatch, args, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["bench", *args, "--out", str(tmp_path), "--step-latency"])
    with pytest.raises(SystemExit):
        droid_replay.main()
    assert "--step-latency requires" in capsys.readouterr().err
