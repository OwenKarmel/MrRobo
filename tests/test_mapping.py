from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from mrrobo.harbor import bench_devices as bench
from mrrobo.harbor import mapping


@pytest.fixture
def connected(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    paths = [tmp_path / f"video{i}" for i in range(3)]
    for p in paths:
        p.touch()
    cameras = {p: str(p) for p in paths}
    ports = {"can1": "usb-1", "can0": "usb-2"}
    for k, v in zip(bench.KEYS, [*ports, *cameras.values()], strict=True):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(bench, "port", ports.__getitem__)
    monkeypatch.setattr(mapping, "discover", lambda: (cameras, ports))
    monkeypatch.setattr(mapping, "bench_lock", nullcontext)
    monkeypatch.setattr(
        mapping, "Stream", Mock(return_value=Mock(frame=None, message=""))
    )
    return list(cameras.values()), ports


def drive(keys):
    screen = Mock()
    screen.getmaxyx.return_value = (25, 88)
    events = iter(keys)
    return mapping.edit(screen, lambda _: next(events))


def test_swap_save_and_reload(connected, monkeypatch):
    paths, ports = connected
    assert "Saved" in drive(
        [
            mapping.curses.KEY_RIGHT,
            mapping.curses.KEY_UP,
            mapping.curses.KEY_LEFT,
            19,
            "Y",
        ]
    )
    assert bench.devices() == (["can0", "can1"], [paths[1], paths[0], paths[2]])
    assert bench.launch_env("inspect-real") == bench.launch_env("rig-real")
    assert bench.launch_env("rig-real")["RIG_CAN_LEFT"] == "can0"
    assert bench.config_path().stat().st_mode & 0o777 == 0o600
    ports["can0"] = "different"
    with pytest.raises(ValueError, match="USB port"):
        bench.launch_env("rig-real")


def test_cancel_no_write(connected):
    assert "discarded" in drive([mapping.curses.KEY_LEFT, 19, "n", "esc"])
    assert not bench.config_path().exists()
    mapping.Stream.return_value.close.assert_called()


def test_duplicate_aliases_rejected(connected, tmp_path):
    paths, ports = connected
    alias = tmp_path / "alias"
    alias.symlink_to(paths[0])
    with pytest.raises(ValueError, match="distinct"):
        bench.store(list(ports), [paths[0], str(alias), paths[2]], ports)
    with pytest.raises(ValueError, match="distinct"):
        bench.store(["can0", "can0"], paths, ports)
    assert not bench.config_path().exists()


def test_cannot_save_after_replug(connected):
    paths, ports = connected
    with pytest.raises(ValueError, match="changed"):
        bench.store(list(ports), paths, dict(ports, can0="old-port"))
    assert not bench.config_path().exists()
