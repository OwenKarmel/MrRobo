"""Exercise worker process boundaries without requiring the NVIDIA driver."""

import asyncio
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mrrobo.config import RunConfig, WorkersConfig
from mrrobo.proxy.sampler import LocalVLLMSampler
from mrrobo.train import sim_mps
from mrrobo.train.loop import RLRun, WorkerPool


def test_pci_order_and_invalid_device(monkeypatch):
    def query(cmd, **kwargs):
        assert cmd[0] == "nvidia-smi"
        return "00000000:82:00.0, GPU-b\n00000000:02:00.0, GPU-a\n"

    monkeypatch.setattr(sim_mps.subprocess, "check_output", query)
    assert sim_mps.device_uuid(0) == "GPU-a"
    assert sim_mps.device_uuid(1) == "GPU-b"
    for index in (-1, 2):
        with pytest.raises(ValueError, match="PCI device"):
            sim_mps.device_uuid(index)
    with pytest.raises(ValueError, match="boolean"):
        WorkersConfig(sim_mps="no")


def test_private_controller_lifetime_and_physical_remapping(tmp_path, monkeypatch):
    control = tmp_path / "controller"
    control.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "root = Path(os.environ['CUDA_MPS_PIPE_DIRECTORY'])\n"
        "assert os.environ['CUDA_VISIBLE_DEVICES'] == '1'\n"
        "if '-f' in sys.argv:\n"
        "    (root/'ready').touch()\n"
        "    while not (root/'end').exists(): time.sleep(0.02)\n"
        "    print('clean exit')\n"
        "else:\n"
        "    cmd = input()\n"
        "    if cmd == 'quit': (root/'end').touch()\n"
        "    elif cmd == 'get_server_list': sys.exit(int(not (root/'ready').exists()))\n"
        "    else: sys.exit(2)\n"
    )
    control.chmod(0o700)
    monkeypatch.setattr(sim_mps, "_CONTROL", str(control))
    monkeypatch.setattr(sim_mps, "device_uuid", lambda gpu: "GPU-device")
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "other")
    with pytest.raises(RuntimeError, match="downstream"), sim_mps.controller(1, tmp_path) as env:
        pipe = Path(env["CUDA_MPS_PIPE_DIRECTORY"])
        assert pipe.is_dir() and pipe.stat().st_mode & 0o077 == 0
        assert os.environ["CUDA_MPS_PIPE_DIRECTORY"] == "other"
        assert env["CUDA_VISIBLE_DEVICES"] == "GPU-device"
        assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        raise RuntimeError("downstream")
    assert not pipe.exists()
    assert "clean exit" in (tmp_path / "mps-g1" / "control.log").read_text()


def test_worker_lifecycle_and_restart_keep_mps_scoped(tmp_path, monkeypatch):
    events = []

    @contextmanager
    def controller(gpu, logs):
        events.append(("start", gpu))
        try:
            yield {"CUDA_VISIBLE_DEVICES": f"GPU-{gpu}", "CUDA_MPS_PIPE_DIRECTORY": str(logs / str(gpu))}
        finally:
            events.append(("stop", gpu))

    class Process:
        def __init__(self, cmd, env, **kwargs):
            self.env = env
            self.alive = True

        def terminate(self):
            self.alive = False
            self.returncode = 1

        def wait(self, timeout):
            assert not self.alive
            return 0

        def poll(self):
            return None if self.alive else 1

    monkeypatch.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
    monkeypatch.setattr(sim_mps, "controller", controller)
    monkeypatch.setattr("mrrobo.train.loop.subprocess.Popen", Process)
    cfg = RunConfig(name="test", workers=WorkersConfig(per_gpu={1: 2, 2: 1}, sim_mps=True))
    pool = WorkerPool(cfg, "http://local", tmp_path)
    assert events == [("start", 1), ("start", 2)]
    assert pool.procs["g1w0"].env["CUDA_VISIBLE_DEVICES"] == "GPU-1"
    assert "CUDA_MPS_PIPE_DIRECTORY" not in os.environ
    pool.procs["g1w0"].terminate()
    pool.check()
    assert pool.procs["g1w0"].env["CUDA_MPS_PIPE_DIRECTORY"] == str(tmp_path / "1")
    with pool.release_gpu(1):
        assert set(pool.procs) == {"g2w0"}
    assert pool.procs["g1w0"].env["CUDA_VISIBLE_DEVICES"] == "GPU-1"
    assert pool.procs["g1w1"].env["CUDA_VISIBLE_DEVICES"] == "GPU-1"
    pool.stop()
    pool.stop()
    assert events == [("start", 1), ("start", 2), ("stop", 2), ("stop", 1)]
    teachers = WorkerPool(cfg, "http://local", tmp_path, teacher_only=True)
    assert "CUDA_MPS_PIPE_DIRECTORY" not in teachers.procs["g1w0"].env
    teachers.stop()
    assert len(events) == 4


def test_controller_cleanup_on_worker_start_failure(tmp_path, monkeypatch):
    closed = []

    @contextmanager
    def controller(gpu, logs):
        try:
            yield {"CUDA_VISIBLE_DEVICES": f"GPU-{gpu}"}
        finally:
            closed.append(gpu)

    monkeypatch.setattr(sim_mps, "controller", controller)
    cfg = RunConfig(
        name="test", workers=WorkersConfig(per_gpu={1: 2}, sim_mps=True, worker_python=str(tmp_path / "missing"))
    )
    with pytest.raises(FileNotFoundError):
        WorkerPool(cfg, "http://local", tmp_path)
    assert closed == [1]


def test_adapter_load_failure_stops_pool_server_and_engine(tmp_path, monkeypatch):
    run = object.__new__(RLRun)
    run.cfg = SimpleNamespace(
        model=SimpleNamespace(init_adapter="adapter"), proxy_host="127.0.0.1", proxy_port=9000,
    )
    run.run_dir = tmp_path
    run.teacher_only = False
    run._pool = None
    run._build = Mock()
    run._serve = asyncio.Event().wait
    engine, pool = Mock(), Mock()
    sampler = object.__new__(LocalVLLMSampler)
    sampler.engine = engine
    sampler.offloading = False
    run.proxy = SimpleNamespace(
        jobs=Mock(), sampler=sampler,
        wake=AsyncMock(side_effect=RuntimeError("bad adapter")),
    )
    monkeypatch.setattr("mrrobo.train.loop.WorkerPool", Mock(return_value=pool))
    monkeypatch.setattr("mrrobo.train.loop.asyncio", SimpleNamespace(sleep=AsyncMock(), create_task=asyncio.create_task))
    with pytest.raises(RuntimeError, match="bad adapter"):
        asyncio.run(run.start())
    assert run._pool is None and run._server.cancelled()
    pool.stop.assert_called_once_with()
    engine.shutdown.assert_called_once_with()
