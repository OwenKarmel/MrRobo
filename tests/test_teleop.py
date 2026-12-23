"""Exercise the local episode protocol without a GPU, headset, or VR checkout."""

import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from mrrobo.rebot import teleop, teleop_worker as worker


@pytest.mark.parametrize("bad", [
    {"version": 0}, {"view": "missing"}, {"targets": []},
    {"targets": [None, [0]]}, {"targets": [[float("nan")] * 7, None]},
    {"targets": [None, [*teleop.LAYOUT.rest[:6], 1.1]]},
])
def test_invalid_command(bad):
    message = {"version": teleop.VERSION, "view": "top", **bad}
    with pytest.raises(ValueError):
        worker.receive(SimpleNamespace(recv=lambda: message))


def test_worker_error_and_restart(tmp_path):
    for _ in range(2):
        episode = teleop.Episode(tmp_path, sys.executable, "unknown", 17)
        try:
            episode.send({"mode": "invalid", "view": "top"})
            assert episode.pipe.poll(15)
            frame = episode.recv()
            assert frame["state"] == "error" and "mode" in frame["note"]
        finally:
            episode.close()
        assert episode.process.poll() is not None


@pytest.mark.parametrize("mode", ["teleop", "demo"])
def test_episode(monkeypatch, mode):
    rest = list(teleop.LAYOUT.rest)
    calls = []
    scene = SimpleNamespace(
        spec=SimpleNamespace(max_env_steps=4),
        guard=SimpleNamespace(measured=[rest, rest], phase="running"),
        reset=lambda task: None, time=0., done=False, success=False,
        images=lambda: [("top", Image.new("RGB", (4, 4))), ("left", Image.new("RGB", (8, 8)))],
    )

    def finish(command):
        calls.append(command)
        scene.done = scene.success = True
        scene.time = 0.05
        return SimpleNamespace(observation=None)

    scene.step = finish
    monkeypatch.setattr(worker, "build_task", lambda spec, seeds: SimpleNamespace(scenes=seeds))
    monkeypatch.setattr(worker, "teleop_step", lambda scene, targets: finish(targets))
    monkeypatch.setattr(worker, "ReBotOracle", lambda spec: SimpleNamespace(
        reset=lambda task: None,
        act=lambda observation: SimpleNamespace(actions=["script"], terminal=False),
    ))
    frames = []
    targets = [rest, None]
    pipe = SimpleNamespace(send=frames.append, recv=lambda: dict(
        version=teleop.VERSION, view="left", targets=targets))
    worker.episode(pipe, scene, 17, {"mode": mode, "view": "top"})
    assert calls == (["script"] if mode == "demo" else [targets])
    first, final = frames
    assert first["state"] == ("running" if mode == "demo" else "ready")
    assert first["image"] != final["image"]
    assert final["state"] == "result" and final["score"] == 1.
    assert final["elapsed"] == .05 and final["version"] == teleop.VERSION
