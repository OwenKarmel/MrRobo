"""Check recorded rollout order and prevent partial replays from passing."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import replay_workers as replay


def test_recover_original_order_and_reject_lost_or_duplicate_groups(tmp_path):
    root = tmp_path
    for key in ("a", "b", "c"):
        path = root / "episodes" / key
        path.mkdir(parents=True)
        (path / "episode.json").write_text(json.dumps({
            "job": {"job_id": key + "-e0", "group_id": key}, "turns": [{}], "outcome": {"success": True},
        }))
        (path / "responses.jsonl").write_text("{}\n")
    logs = tmp_path / "workers"
    logs.mkdir()
    (logs / "g1w1.log").write_text("[g1w1] group=a attempts=1\n")
    log = logs / "g1w0.log"
    log.write_text("[g1w0] group=c attempts=1\n[g1w0] group=b attempts=1\n[g1w0] group=b PhysX backend=batched\n")
    orders, groups = replay.recordings(root, 1)
    assert orders == [["c", "b"], ["a"]] and len(groups) == 3
    with pytest.raises(ValueError, match="exactly 2"):
        replay.recordings(root, 2)
    log.write_text(log.read_text() + "[g1w0] group=a attempts=1\n")
    with pytest.raises(ValueError, match="assignment"):
        replay.recordings(root, 1)
    (root / "episodes" / "a" / "responses.jsonl").unlink()
    with pytest.raises(ValueError, match="responses"):
        replay.recordings(root, 1)


def test_inspect_reports_different_intermediate_results_and_actual_call_counts(tmp_path):
    work = tmp_path / "w0"
    work.mkdir()
    event = {"success": True, "grasp": True}
    groups = {"g": [("e0", 3, event), ("e1", 4, event)]}
    summary = {"status": "scored", "outcome": event, "env_steps": 2}
    rows = [summary, {**summary, "outcome": {"success": True, "grasp": False}}]
    (work / "g.json").write_text(json.dumps(rows))
    for k in ("e0", "e1"):
        np.savez(work / f"{k}.npz", actions=np.zeros((2, 3)), calls=3, success=True, status="scored",
                 substep_joint_pos=np.zeros((2, 1, 8, 12)))
    result = replay.inspect(tmp_path, [["g"]], groups, link=True)
    assert result["changes"] == {"e1": {"calls": [4, 3], "original": event, "replay": rows[1]["outcome"]}}
    assert result["commands"] == 4 and result["ticks"] == 32 and result["calls"] == 6
    assert (tmp_path / "e1.npz").resolve() == work / "e1.npz"
    rows[0]["env_steps"] = 3
    (work / "g.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Incomplete"):
        replay.inspect(tmp_path, [["g"]], groups)


@pytest.mark.parametrize("mode", ["stock", "rollout"])
def test_replay_uses_unmodified_simulator_for_stock_only(tmp_path, monkeypatch, mode):
    args = SimpleNamespace(mode=mode, worker_python="kit", input=tmp_path, gpu=2, out=tmp_path, mps=False)
    cfg = SimpleNamespace(workers=SimpleNamespace(rollout_lanes=8, compact_pairs=True))
    cmds = []

    def launch(cmd, **kw):
        assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "2"
        cmds.append(cmd)
        return SimpleNamespace(returncode=0, poll=lambda: 0)

    monkeypatch.setattr(replay.subprocess, "Popen", launch)
    timing = replay.run_workers(args, cfg, [["b", "a"], ["c"]], tmp_path)
    assert len(cmds) == 2 and not timing["mps"]
    assert cmds[0].index("b") < cmds[0].index("a")
    for cmd in cmds:
        assert "--substeps" in cmd and "--limit-to-recording" in cmd
        assert ("--replay-construction" in cmd) == (mode == "stock")
        assert ("isaac_sim_accelerator" in cmd) == ("--compact-pairs" in cmd) == (mode == "rollout")
