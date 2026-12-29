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
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    task = tmp_path / "task"
    generate(task, "rig-real", "uncap-bottle")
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
    assert kwargs["env"]["RIG_TASK"] == "uncap-bottle"


@pytest.mark.parametrize("tripped,matched", [(True, True), (False, True), (True, False)])
def test_watch_only_stops_the_tripped_trial(monkeypatch, tripped, matched):
    import json
    from unittest.mock import Mock

    from mrrobo.harbor import rig_watch

    container = "a" * 64
    monkeypatch.setenv("RIG_ADMIN_TOKEN", "test")
    body = json.dumps({"task_ended": True, "termination": {"reason": "fault"} if tripped else None})
    monkeypatch.setattr(rig_watch, "local_request", Mock(return_value=(200, body)))
    monkeypatch.setattr(rig_watch.subprocess, "check_output", Mock(return_value=container if matched else "b"*64))
    stop = Mock()
    monkeypatch.setattr(rig_watch.subprocess, "run", stop)
    rig_watch.watch("docker", container, "trial")
    if tripped and matched:
        assert stop.call_args.args[0] == ["docker", "stop", "--time", "0", container]
    else:
        stop.assert_not_called()


def test_pool_autodetect_only_virtual_and_keep_driver_check(lease, monkeypatch):
    del lease["RIG_CAMERA_POOL"]
    nodes = []
    def virtual(root, pattern):
        assert str(root) == "/sys/devices/virtual/video4linux"
        return iter(nodes)
    monkeypatch.setattr(Path, "glob", virtual)
    with pytest.raises(ValueError, match="v4l2loopback"):
        launch.camera_pool(lease)
    nodes.extend(map(Path, ("video16","video8","video12")))
    assert launch.camera_pool(lease) == [["/dev/video8","/dev/video12","/dev/video16"]]
    monkeypatch.setattr(launch,"_video",lambda p:(Path(p),os.makedev(81,int(p[10:]))))
    monkeypatch.setattr(launch,"_loopback",lambda _:False)
    with pytest.raises(RuntimeError, match="loopback"), launch.cameras(lease, direct=False):
        pytest.fail("unverified virtual device")
    nodes.append(Path("video20"))
    with pytest.raises(ValueError,match="RIG_CAMERA_POOL"):
        launch.camera_pool(lease)
    assert launch.camera_pool({"RIG_CAMERA_POOL":"a,b,c"}) == [["a","b","c"]]


def test_rig_real_reports_host_requirements(monkeypatch):
    from mrrobo.harbor import backends
    monkeypatch.delenv("RIG_CAMERA_POOL", raising=False)
    monkeypatch.delenv("RIG_ENGINE", raising=False)
    monkeypatch.setattr(backends.shutil,"which", lambda _:None)
    monkeypatch.setattr(os,"geteuid",lambda:1000)
    monkeypatch.setattr(Path, "glob", lambda *args: iter(()))
    message = backends.missing("rig-real",[])
    assert "docker" in message and "v4l2loopback" not in message
    assert "Docker Compose" in backends.missing("inspect-real",[])
    monkeypatch.setattr(backends.shutil, "which", lambda _: "/usr/bin/docker")
    assert not backends.missing("inspect-real", [])
    assert not backends.missing("rig-real", [])


@pytest.mark.parametrize("setting,numbers", [
    ("", "12,16,18"),
    ("/dev/video20,/dev/video22,/dev/video24", "20,22,24"),
])
def test_create_cameras_after_boot(monkeypatch, setting, numbers):
    nodes = []
    calls = []
    monkeypatch.setattr(launch, "_virtual_nodes", lambda: nodes)
    monkeypatch.setattr(Path, "exists", lambda p: str(p) == "/dev/video14")
    monkeypatch.setattr(Path, "is_symlink", lambda p: False)
    monkeypatch.setattr(Path, "is_char_device", lambda p: True)
    monkeypatch.setattr(os, "access", lambda *args: True)
    monkeypatch.setattr(os, "geteuid", lambda: 1000)

    def load(command, **kwargs):
        calls.append(command)
        nodes.extend(Path("video" + n) for n in numbers.split(","))
        return subprocess.CompletedProcess(command, 0, stderr="")

    monkeypatch.setattr(subprocess, "run", load)
    env = {"RIG_CAMERA_POOL": setting}
    expected = [["/dev/video" + n for n in numbers.split(",")]]
    assert launch.ensure_camera_pool(env) == expected
    assert launch.ensure_camera_pool(env) == expected
    assert len(calls) == 1
    assert calls[0][:5] == ["/usr/bin/sudo", "-n", "--", "/usr/sbin/modprobe", "v4l2loopback"]
    assert "video_nr=" + numbers in calls[0]
    assert "exclusive_caps=1,1,1" in calls[0]


def test_camera_setup_failure(monkeypatch):
    monkeypatch.setattr(launch, "_virtual_nodes", lambda: [])
    monkeypatch.setattr(Path, "exists", lambda p: False)
    monkeypatch.setattr(Path, "is_symlink", lambda p: False)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(
        a, 1, stderr="Module not found"))
    with pytest.raises(ValueError, match="Module not found"):
        launch.ensure_camera_pool({})
