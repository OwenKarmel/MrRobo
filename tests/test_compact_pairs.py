"""Check the opt-in allocation independently of a local Kit installation."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mrrobo.embodiments.group import GroupSim


class Physics:
    def __init__(self):
        self.gpu_found_lost_aggregate_pairs_capacity = 2**25
        self.gpu_max_rigid_contact_count = 2**23
        self.gpu_max_num_partitions = 8


@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize("enabled", [True, False])
def test_only_adjusts_aggregate_capacity_on_request(monkeypatch, default, enabled):
    monkeypatch.setitem(sys.modules, "isaaclab_physx.physics", SimpleNamespace(PhysxCfg=Physics))
    monkeypatch.setitem(sys.modules, "isaac_sim_accelerator.rollout", SimpleNamespace(configure_cameras=lambda *a: None))
    sim = GroupSim(Path("harbor/droid/banana_in_bowl"), 8, compact_pairs=enabled)
    supplied = None if default else Physics()
    cfg = SimpleNamespace(sim=SimpleNamespace(physics=supplied))
    sim._configure_env(cfg)
    physics = cfg.sim.physics
    if not default or not enabled:
        assert physics is supplied
    if physics is not None:
        values = vars(Physics())
        if enabled:
            values["gpu_found_lost_aggregate_pairs_capacity"] = 2**20
        assert vars(physics) == values


def test_requires_eight_clones():
    with pytest.raises(ValueError, match="eight"):
        GroupSim(Path("harbor/droid/banana_in_bowl"), 16, compact_pairs=True)


def test_drop_warning_excludes_old_log_and_handles_a_split_write(monkeypatch, tmp_path):
    from mrrobo.config import RunConfig, WorkersConfig
    from mrrobo.train.loop import WorkerPool

    monkeypatch.setattr(WorkerPool, "_spawn", lambda *a: None)
    log = tmp_path / "g1w0.log"
    notice = b"increase PxGpuDynamicsMemoryConfig::foundLostAggregatePairsCapacity to 1100000"
    log.write_bytes(notice + b"\n")
    cfg = RunConfig("test", workers=WorkersConfig(per_gpu={1: 1}, rollout_lanes=8, compact_pairs=True))
    pool = WorkerPool(cfg, "", tmp_path)
    with log.open("ab") as stream:
        stream.write(b"normal output\n" * 100 + notice[:40])
        stream.flush()
        pool.check_pair_buffers()
        stream.write(notice[40:])
    with pytest.raises(RuntimeError, match="aggregate pair overflow"):
        pool.check_pair_buffers()
