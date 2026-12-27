"""Synthetic guest state. The smoke suites also run the preflight in real containers."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from mrrobo.harbor import preflight


@pytest.fixture
def clean(monkeypatch, tmp_path):
    fields = {k: "0000000000000000" for k in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")}
    fields["NoNewPrivs"] = "1"
    status = tmp_path / "proc/self/status"
    status.parent.mkdir(parents=True)
    status.write_text("".join(f"{k}:\t{v}\n" for k, v in fields.items()))
    (tmp_path / "dev").mkdir()
    (tmp_path / "policy").mkdir()
    (tmp_path / "policy/.claimed").touch()
    (tmp_path / "policy/agent.sock").touch()
    monkeypatch.setattr(preflight, "Path", lambda path: tmp_path / path.removeprefix("/"))
    monkeypatch.setattr(Path, "is_socket", lambda p: p.name == "agent.sock" and p.is_file())
    state = SimpleNamespace(net=["lo"], f_flag=os.ST_RDONLY)
    monkeypatch.setattr(preflight.os, "statvfs", lambda _: state)
    monkeypatch.setattr(preflight.socket, "if_nameindex", lambda: enumerate(state.net))
    for name in list(os.environ):
        if name.startswith(("MRROBO_", "RIG_")):
            monkeypatch.delenv(name)
    preflight.check("inspect-robots", "none")
    return tmp_path, status, state


@pytest.mark.parametrize("field", ["CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb", "NoNewPrivs"])
def test_each_privilege_check(clean, field):
    _, status, _ = clean
    value = 0 if field == "NoNewPrivs" else 1
    with status.open("a") as stream:
        stream.write(f"{field}:\t{value}\n")
    with pytest.raises(RuntimeError):
        preflight.check("inspect-robots", "none")


@pytest.mark.parametrize("path", ["dev/nvidia0", "run/rigd", "bus", "inspect-export", "rig-export",
                                  "var/run/docker.sock", "run/podman/podman.sock", "episodes"])
def test_private_paths_absent(clean, path):
    root, _, _ = clean
    (root / path).mkdir(parents=True)
    with pytest.raises(RuntimeError):
        preflight.check("inspect-robots", "none")


def test_network_mount_and_private_settings(clean, monkeypatch):
    _, _, state = clean
    state.net.append("eth0")
    with pytest.raises(RuntimeError, match="interfaces"):
        preflight.check("inspect-robots", "none")
    state.net.pop()
    state.f_flag = 0
    with pytest.raises(RuntimeError, match="writable"):
        preflight.check("inspect-robots", "none")
    state.f_flag = os.ST_RDONLY
    monkeypatch.setenv("MRROBO_SETTINGS", "unexpected")
    with pytest.raises(RuntimeError, match="variables"):
        preflight.check("inspect-robots", "none")


def test_virtual_rig_waits_for_live_status(clean, monkeypatch):
    _, _, state = clean
    state.net.extend(["can0", "can1"])
    statuses = iter([503, 200])
    calls = []

    def connect(host, port, *, timeout):
        assert (host, port, timeout) == ("127.0.0.1", 7400, 3)
        return SimpleNamespace(
            request=lambda method, path: calls.append((method, path)),
            getresponse=lambda: SimpleNamespace(status=next(statuses)),
            close=lambda: calls.append("closed"),
        )

    monkeypatch.setattr(preflight.http.client, "HTTPConnection", connect)
    with pytest.raises(RuntimeError, match="waiting for Rigd"):
        preflight.check("rig-fake", "none")
    preflight.check("rig-fake", "none")
    assert calls == [("GET", "/health"), "closed"] * 2
