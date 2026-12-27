"""The launcher tests use temporary files and simulated device identities only."""

import fcntl
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mrrobo.harbor import rig_launch as launch
from mrrobo.harbor.agentic_tasks import generate


@pytest.mark.parametrize("flag", [
    "--mounts", "--ek", "--extra-docker-compose", "--config", "--path", "-p", "--artifact",
    "--no-delete", "--stream", "--verifier", "--repo", "--task-git-url", "--env-import-path",
])
def test_no_extra_grants_or_task_selectors(flag):
    with pytest.raises(ValueError):
        launch.options([flag, "other"])


@pytest.mark.parametrize("argv", [
    ["--env=other"], ["-n", "2"], ["-k", "2"], ["--override-gpus=2"], ["--max-retries", "2"],
    ["-a", "--stream"], ["--agent-env"], ["--force-build=false"],
    ["-m", "model", "--model=second"], ["--model", "model", "-m", "second"],
    ["--model=first", "--model=second"],
])
def test_unrecognized_settings(argv):
    with pytest.raises(ValueError):
        launch.options(argv)


def test_single_isolated_trial(monkeypatch):
    monkeypatch.delenv("RIG_ENGINE", raising=False)
    engine, args = launch.options(["-a", "oracle", "-e", "podman", "--cpus=ignore", "-o", "jobs"])
    assert engine == "podman"
    assert args == ["-a", "oracle", "--cpus", "ignore", "-o", "jobs", "--force-build", "--delete",
                    "--max-retries", "0", "--ek", "auto_mounting=false", "--override-gpus", "0"]


@pytest.fixture
def lease(tmp_path, monkeypatch):
    def identity(path):
        n = int(path)
        return Path(f"/dev/video{n}"), os.makedev(81, n)

    monkeypatch.setattr(launch, "_video", identity)
    monkeypatch.setattr(launch, "_loopback", lambda _: True)
    monkeypatch.setattr(launch.subprocess, "check_output", lambda *a, **kw: b"")
    return {
        "RIG_CAMERA_POOL": "12,14,16", "RIG_TRIAL": "trial-1", "RIG_ENGINE": "docker",
        "RIG_CAMERA_LOCK_DIR": str(tmp_path / "locks"),
    }


def test_exclusive_leases_and_release(lease):
    with launch.cameras(lease, direct=False):
        assert lease["RIG_CAM_LEFT"] == "/dev/video14"
        with pytest.raises(RuntimeError, match="No suitable"), launch.cameras(dict(lease), direct=False):
            pytest.fail("the first lease is live")
        other = dict(lease, RIG_TRIAL="trial-2", RIG_CAMERA_POOL="12,14,16 20,22,24")
        with launch.cameras(other, direct=False):
            assert other["RIG_CAM_TOP"] == "/dev/video20"
    with launch.cameras(dict(lease), direct=False):
        pass


def test_interrupted_trial_quarantines_devices(lease):
    with pytest.raises(InterruptedError), launch.cameras(lease, direct=False):
        raise InterruptedError
    with pytest.raises(RuntimeError, match="uncleared"), launch.cameras(lease, direct=False):
        pytest.fail("the lease still needs operator review")


def test_marker_outlives_launcher_process(lease):
    # A real process exit drops its kernel locks without running any Python
    # cleanup. There are no actual cameras or containers in this test.
    child = """
import os
from pathlib import Path
from mrrobo.harbor import rig_launch as launch

launch._video = lambda path: (Path(path), os.makedev(81, int(path)))
launch._loopback = lambda node: True
with launch.cameras(dict(os.environ), direct=False):
    os._exit(77)
"""
    result = subprocess.run([sys.executable, "-c", child], check=False, env={**os.environ, **lease}, timeout=15)
    assert result.returncode == 77
    files = list(Path(lease["RIG_CAMERA_LOCK_DIR"]).iterdir())
    assert len(files) == 3
    for file in files:
        with file.open("r+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert lock.read().strip() == lease["RIG_TRIAL"]
    other = dict(lease, RIG_TRIAL="trial-2", RIG_CAMERA_POOL="20,22,16")
    with pytest.raises(RuntimeError, match="uncleared"), launch.cameras(other, direct=False):
        pytest.fail("a single shared node should block the entire triple")
    other["RIG_CAMERA_POOL"] = "20,22,24"
    with launch.cameras(other, direct=False):
        assert other["RIG_CAM_RIGHT"] == "/dev/video24"


def test_failed_teardown_quarantines_devices(lease, monkeypatch):
    monkeypatch.setattr(launch.subprocess, "check_output", lambda *a, **kw: b"running-id")
    with pytest.raises(ValueError, match="retained"), launch.cameras(lease, direct=False):
        pass
    with pytest.raises(RuntimeError, match="uncleared"), launch.cameras(lease, direct=False):
        pytest.fail("the lease still needs operator review")


def test_wrong_device_types_and_duplicate_nodes(lease, monkeypatch):
    with pytest.raises(RuntimeError, match="duplicate"), launch.cameras(
        dict(lease, RIG_CAMERA_POOL="12,14,12"), direct=False,
    ):
        pytest.fail("duplicate devices")
    monkeypatch.setattr(launch, "_loopback", lambda _: False)
    with pytest.raises(RuntimeError, match="loopback"), launch.cameras(lease, direct=False):
        pytest.fail("physical camera assigned to a virtual rig")
    with launch.cameras(dict(lease, RIG_TOP="12", RIG_LEFT="14", RIG_RIGHT="16"), direct=True):
        pass


def test_hardware_label_matches_task(lease, tmp_path, monkeypatch):
    task = tmp_path / "task"
    generate(task, "rig-real", "block_in_bin")
    for k, v in lease.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("RIG_LOG", str(tmp_path / "recordings"))
    monkeypatch.setattr(launch.subprocess, "check_output",
                        lambda args, **kwargs: "0.30.0" if args[0] == "harbor" else b"")
    commands = []
    monkeypatch.setattr(launch.subprocess, "run", lambda command, **kwargs: commands.append((command, kwargs)))
    launch.main("hardware-stub", str(task), "-a", "oracle")
    [(cmd, kwargs)] = commands
    assert cmd[:2] == ["hardware-stub", str(task)]
    assert kwargs["env"]["RIG_TASK"] == "block_in_bin"
