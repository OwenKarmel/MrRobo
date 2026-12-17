import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.compare_replays import compare
from benchmarks.hash_replays import digest


@pytest.mark.parametrize("record", [True, False])
def test_rollout_recorder_initializes_after_start_and_before_requests(monkeypatch, tmp_path, record):
    from benchmarks import grpo_rollouts as bench

    events = []

    class Run:
        cache_retries = 0

        def __init__(self, cfg):
            assert cfg.sampling.kv_offload_gib == 32
            assert cfg.sampling.kv_prefix_tokens == 64

        def _task_path(self, name):
            return name

        async def start(self):
            events.append("start")
            self.proxy = SimpleNamespace()

        async def rollouts(self, groups, size, prefix):
            events.append((self.proxy.record_responses, len(groups), size, prefix))
            raise RuntimeError("end of mock rollout")

        async def aclose(self):
            events.append("closed")

    monkeypatch.setattr(bench, "RLRun", Run)
    args = ["--adapter", str(tmp_path), "--out", str(tmp_path / "benchmark"), "--host-kv", "32",
            "--kv-prefix-tokens", "64", "--size", "8"]
    if record:
        args.append("--record-responses")
    with pytest.raises(RuntimeError, match="end of mock"):
        asyncio.run(bench.benchmark(bench.arguments(args)))
    assert events == ["start", (record, 3, 8, "bench0"), "closed"]


def test_policy_replay_accepts_compact_responses_and_checks_recording_length(tmp_path):
    from benchmarks.policy_replay import inputs

    dest = tmp_path / "episodes" / "a"
    dest.mkdir(parents=True)
    job = {"group_id": "g", "episode_key": "g/a", "task_dir": "toy", "seed": 123, "agent": {"call_budget": 50}}
    (dest / "episode.json").write_text(json.dumps({"job": job, "turns": [{}, {}]}))
    response = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    transcript = dest / "responses.jsonl"
    line = json.dumps(response) + "\n"
    transcript.write_text(line)
    with pytest.raises(ValueError, match="Incomplete"):
        inputs(tmp_path, "g", 1)
    transcript.write_text(line * 2)
    jobs, replies = inputs(tmp_path, "g", 1, limit_to_recording=True)
    assert replies == {"g/a": [response, response]}
    assert jobs[0]["agent"]["call_budget"] == 2
    transcript.unlink()
    wire = tmp_path / "eval_logs" / "g__a" / "wire" / "run" / "scene"
    wire.mkdir(parents=True)
    (wire / "calls.jsonl").write_text((json.dumps({"response": response}) + "\n") * 2)
    assert inputs(tmp_path, "g", 1) == ([job], replies)


def trace(width=1):
    state = {
        "seed": 2,
        "trial_seed": 44,
        "actions": np.zeros((4, 5)),
        "joint_pos": np.zeros((5, width, 13)),
        "joint_vel": np.zeros((5, width, 13)),
        "end": np.zeros((5, width), dtype=np.int8),
        "pos_mug": np.zeros((5, width, 3)),
        "force_mug": np.zeros((5, width, 1, 3)),
        "progress_reach": np.zeros((4, width)),
        "quat_mug": np.tile([0.0, 0.0, 0.0, 1.0], (5, width, 1)),
        "frame_steps": np.array([0, 1]),
        "rgb_cam": np.tile(np.arange(12, dtype=np.uint8).reshape(2, 2, 3), (2, width, 1, 1, 1)),
    }
    state["end"][-1, :] = 1
    return state


def test_compare_lanes_end_before_autoreset():
    ref, test = trace(), trace(3)
    test["pos_mug"][-1] = 123
    test["end"][3, 1] = -1
    test["pos_mug"][3, 1] = 456
    test["force_mug"][2, 1, 0, 0] = 3
    test["progress_reach"][1, 1] = 0.5
    test["quat_mug"][:, 2] *= -1
    rows = compare(ref, test)
    assert all(r["max_pos_m"] == 0 and r["max_angle_rad"] == 0 for r in rows)
    assert [r["contact_disagreements"] for r in rows] == [0, 1, 0]
    assert rows[1]["progress_error"] == 0.5
    assert rows[1]["max_force_n"] == 3
    assert rows[1]["step_delta"] == -1 and rows[1]["end"] == -1


def test_digest_counts_active_substeps_and_keeps_raw_bits(tmp_path):
    data = trace(2)
    data["end"][2, 0] = 1
    data["end"][-1, 1] = 0
    path = tmp_path / "demo.npz"

    def read():
        np.savez(path, **data)
        return digest([tmp_path])

    with pytest.raises(ValueError, match="--substeps"):
        read()
    for key in ("joint_pos", "joint_vel", "pos_mug", "quat_mug", "force_mug"):
        data[f"substep_{key}"] = np.repeat(data[key][:-1, :, None], 8, axis=2)
    start = read()
    assert (start["lanes"], start["ticks"], start["elements"]) == (2, 48, 48 * (26 + 3 + 4))
    data["substep_pos_mug"][2, 0] = 2.0
    data["substep_force_mug"][:, :] = 9.0
    data["rgb_cam"][:] = 64
    assert read() == start
    data["substep_joint_pos"][1, 0, -1, -1] = -0.0
    assert read()["motion"] != start["motion"]
    data["progress_reach"][-1, 1] = 0.5
    assert read()["events"] != start["events"]
    data["actions"][0, 0] = 1.0
    assert read()["actions"] != start["actions"]
    with pytest.raises(ValueError, match="Duplicate"):
        digest([tmp_path, tmp_path])
    data["substep_pos_mug"][0, 1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid substep_pos_mug"):
        read()


def test_compare_every_physics_tick_including_terminal_before_autoreset():
    ref, test = trace(), trace()
    for run in (ref, test):
        for key in ("joint_pos", "joint_vel", "pos_mug", "quat_mug", "force_mug"):
            run[f"substep_{key}"] = np.repeat(run[key][:-1, :, None], 8, axis=2)
    test["substep_joint_vel"][0, 0, 4, 1] = 2.5
    test["substep_pos_mug"][-1, 0, -1, 1] = 0.1
    test["substep_force_mug"][-1, 0, -1, 0, 1] = 10
    test["pos_mug"][-1] = 999
    row = compare(ref, test)[0]
    assert row["substeps"] == 32
    assert json.loads(json.dumps(row, allow_nan=False))["substeps"] == 32
    assert row["max_joint_vel_rad_s"] == 2.5
    assert row["max_pos_m"] == 0.1
    assert row["max_force_n"] == 10 and row["contact_disagreements"] == 1
    assert row["force_120hz"] == {
        "samples": 32, "nonzero": 0, "different": 1, "outliers": 1,
        "contacts_changed": 1, "sum_squared_n2": 100.0, "peak_n": 10.0,
        "peak_after_rtol_n": 10.0,
    }
    test["end"][3] = 1
    test["force_mug"][2, 0, 0, 0] = 11
    early = compare(ref, test)[0]
    assert early["force_outliers"] == 1 and early["max_force_n"] == 11
    assert early["force_120hz"]["samples"] == 24 and early["force_120hz"]["outliers"] == 0
    test["substep_pos_mug"] = test["substep_pos_mug"][:, :, :7]
    with pytest.raises(ValueError, match="eight"):
        compare(ref, test)
    del test["substep_pos_mug"]
    with pytest.raises(ValueError, match="substep fields"):
        compare(ref, test)


def test_reject_incomparable_replays():
    ref, test = trace(), trace(2)
    test["joint_pos"][2, 1, 4] = float("nan")
    with pytest.raises(ValueError, match="Invalid trace"):
        compare(ref, test)
    test["actions"][0, 1] = 1
    with pytest.raises(ValueError, match="Action"):
        compare(ref, test)


def test_compare_includes_final_grader_and_requires_complete_traces():
    ref, test = trace(), trace()
    test["progress_reach"][-1] = 0.625
    assert compare(ref, test)[0]["progress_error"] == 0.625
    test["pos_mug"] = test["pos_mug"][:-1]
    with pytest.raises(ValueError, match="Incomplete"):
        compare(ref, test)
    ref, test = trace(), trace()
    ref["status"], test["status"] = "scored", "policy_error"
    with pytest.raises(ValueError, match="status"):
        compare(ref, test)
    test = trace()
    del test["force_mug"]
    with pytest.raises(ValueError, match="sensor fields"):
        compare(ref, test)


def test_flat_frames_fail_cli_and_keep_both_camera_timestamps_and_physics(tmp_path, monkeypatch):
    from benchmarks.compare_replays import main

    ref, test = trace(), trace()
    ref["rgb_cam"][0] = test["rgb_cam"][1] = 0
    test["pos_mug"][1, 0, 0] = 0.01
    with pytest.raises(ValueError, match="Invalid images"):
        compare(ref, test)
    for name, values in (("ref", ref), ("test", test)):
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "job.npz", **values)
    report = tmp_path / "report.jsonl"
    monkeypatch.setattr("sys.argv", ["compare", str(tmp_path / "ref"), str(tmp_path / "test"), "--out", str(report)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    row = json.loads(report.read_text())
    assert row["flat_frames"] == {"rgb_cam": {"reference": [0], "candidate": [1]}}
    assert row["max_pos_m"] == 0.01


def test_force_tolerance_scales_with_force_and_never_masks_contact_flags():
    ref, test = trace(), trace()
    ref["force_mug"][1, 0, 0, 0] = 200.0
    test["force_mug"][1, 0, 0, 0] = 200.00006
    ref["force_mug"][2, 0, 0, 0] = 0.009999
    test["force_mug"][2, 0, 0, 0] = 0.010001
    assert compare(ref, test)[0]["force_outliers"] == 2
    row = compare(ref, test, force_atol=1e-5, force_rtol=1e-6)[0]
    assert row["force_outliers"] == 0 and row["contact_disagreements"] == 1
    assert row["max_force_n"] == pytest.approx(6e-5)
    assert row["cameras"] == {"rgb_cam": {"frames": 2, "mean_mae": 0.0}}
    with pytest.raises(ValueError, match="tolerances"):
        compare(ref, test, force_rtol=float("nan"))
