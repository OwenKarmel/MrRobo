import json
import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mrrobo.harbor import console
from mrrobo.harbor.agentic_tasks import generate
from mrrobo.rigd.protocol import MIT, Feedback
from mrrobo.rigd.safety import Guard
from mrrobo.rigd.server import Server


def test_console_preview_is_host_only(tmp_path, monkeypatch):
    task = tmp_path / "real"
    generate(task, "rig-real")
    monkeypatch.setenv("RIG_ADMIN_TOKEN", "secret-token")

    def snapshot():
        return {p: p.read_bytes() for p in task.rglob("*") if p.is_file()}

    before = snapshot()
    title, sections = console.preview(task, ["-a", "terminus-2"])
    assert "terminus-2" in title
    assert (
        dict(sections)["Physical Rigd prompt v1.1"]
        == before[task / "instruction.md"].decode()
    )
    assert "/workspace/AGENTS.md" not in dict(sections)
    assert any("Task Description" in text for _, text in sections)
    assert "secret-token" not in str(sections)
    assert before == snapshot()
    generate(tmp_path / "direct", "rig-direct")
    with pytest.raises(ValueError, match="guarded"):
        console.preview(tmp_path / "direct", [])


@pytest.mark.parametrize(
    "seq,key",
    [
        ([27, -1], "esc"),
        ([27, 11], "disable"),
        ([27, 17], "quit"),
        (list(b"\x1b[113;7u"), "quit"),
        (list(b"\x1b[27;7;113~"), "quit"),
        ([17], "quit"),
        (list(b"\x1b[113;5u"), "quit"),
        (list(b"\x1b[27;5;113~"), "quit"),
        ([113], "q"),
        ([11], "disable"),
        (list(b"\x1b[107;5u"), "disable"),
        (list(b"\x1b[27;5;107~"), "disable"),
        ([13], "enter"),
        ([32], " "),
        (list(b"\x1b[107;7u"), "disable"),
        (list(b"\x1b[200~"), "paste"),
    ],
)
def test_keys(seq, key):
    screen = Mock()
    screen.get_wch.return_value = chr(seq[0])
    screen.getch.side_effect = seq[1:]
    assert console.keypress(screen) == key


def test_live_trajectory(tmp_path):
    directory = tmp_path / "trial" / "agent"
    directory.mkdir(parents=True)
    (directory / "trajectory.json").write_text(
        json.dumps(
            {
                "steps": [
                    {"source": "user", "message": "prompt"},
                    {
                        "source": "agent",
                        "message": "Inspect\033[2J",
                        "tool_calls": [
                            {
                                "function_name": "bash_command",
                                "arguments": {"keystrokes": "ls\npwd"},
                            }
                        ],
                        "observation": {"results": [{"content": "file"}]},
                    },
                ]
            }
        )
    )
    stop = threading.Event()
    updates = queue.Queue()
    reader = threading.Thread(target=console.watch_logs, args=(tmp_path, stop, updates))
    reader.start()
    try:
        kind, content = updates.get(timeout=2)
        assert kind == "feed"
        assert content[1:] == [("Tool  /  bash_command", "ls\npwd"), ("Output", "file")]
        assert "\033" not in str("".join(row for _, row in console.lines(content, 80)))
    finally:
        stop.set()
        reader.join()


def test_hold_cancel_release_and_lockout(tmp_path, monkeypatch):
    server = Server(
        "127.0.0.1", 0, b"token", buses=Mock(), root=tmp_path, backend="real"
    )
    ep = server.episode
    g = ep.guard
    clock = SimpleNamespace(monotonic=lambda: ep.start + now)
    monkeypatch.setattr("mrrobo.rigd.server.time", clock)
    now = 0
    try:
        for key, m in g.motors.items():
            m.enabled = True
            m.last_feedback = 0
            g.observe(key, Feedback(m.target.position, mode=2), 0)
        assert server.api("/cancel", {})[0] == 409
        assert server.api("/release", {})[0] == 409
        assert server.api("/hold", {})[0] == 200
        assert server.api("/safety", {})[1]["operator_ended"]
        assert len(list(g.tick(0))) == 14
        assert server.api("/park", {})[0] == 200
        assert server.api("/cancel", {})[0] == 200
        assert g.phase == "holding" and not g.termination
        list(g.tick(0.01))
        old = {key: m.target.position for key, m in g.motors.items()}
        assert server.api("/release", {})[0] == 200
        for m in g.motors.values():
            m.last_feedback = 0.12
        frames = list(g.tick(0.12))
        assert all(f.kind == MIT for _, f in frames)
        for key, m in g.motors.items():
            if key[1] == 7:
                assert 0 < m.target.position - old[key] < 0.0023
            else:
                assert m.target.position == old[key]
        now = 0.25
        list(g.tick(now))
        assert g.phase == "holding" and g.termination
        assert server.api("/release", {})[0] == 409
        assert server.api("/judge", {"success": True})[0] == 409
        assert server.api("/estop", {})[0] == 200
        assert server.api("/hold", {})[0] == 409
    finally:
        ep.finish()
        server.http.server_close()


def test_release_never_enables_and_stops_at_open():
    g = Guard(lambda *a, **kw: None)
    g.operator_hold(0)
    g.motors[0, 7].enabled = True
    assert not g.operator_release(0)
    g.motors[1, 7].enabled = True
    assert g.operator_release(0)
    for i in range(250):
        now = i * 0.006
        list(g.tick(now))
        for bus in (0, 1):
            g.observe((bus, 7), Feedback(g.motors[bus, 7].target.position), now)
    assert g.phase == "holding"
    assert all(g.motors[b, 7].target.position > 0.97 for b in (0, 1))
    assert sum(m.enabled for m in g.motors.values()) == 2


def test_review_and_reset_never_start_without_enter(monkeypatch):
    monkeypatch.delenv("RIG_ADMIN_TOKEN", raising=False)
    monkeypatch.setenv("RIG_OPERATOR_PRESENT", "yes")
    screen = Mock()
    screen.getmaxyx.return_value = (24, 80)
    for attr in ("raw", "set_escdelay", "has_colors"):
        monkeypatch.setattr(console.curses, attr, lambda *a: False)
    monkeypatch.setattr(console.backends, "mode_of", lambda _: "rig-real")
    monkeypatch.setattr(console.backends, "missing", lambda *_: "")
    monkeypatch.setattr(console, "authorize_rigd", Mock())
    monkeypatch.setattr(console, "ensure_camera_pool", Mock())
    monkeypatch.setattr(console, "preview", lambda *a: ("test", [("task", "pick")]))
    trial = SimpleNamespace(
        status={},
        notice="",
        feed=[],
        socket="",
        log="",
        stop=Mock(is_set=lambda: True),
        refresh=Mock(),
        graded=True,
        process=Mock(returncode=0, poll=lambda: 0),
    )
    start = Mock(return_value=trial)
    monkeypatch.setattr(console, "Trial", start)
    keys = iter(
        [
            "r",
            "paste",
            "enter",
            "pasted",
            "enter",
            "enter",
            "paste",
            "y",
            "pasted",
            "esc",
            "enter",
            "y",
            "r",
            "enter",
            "n",
            "quit",
        ]
    )
    monkeypatch.setattr(console, "keypress", lambda _: next(keys))
    console.run(screen, "task", [], [])
    start.assert_called_once()
    console.ensure_camera_pool.assert_called_once()


def test_operator_loss_revokes_control(tmp_path):
    buses = Mock()
    server = Server(
        "127.0.0.1", 0, b"token", buses=buses, root=tmp_path, backend="real"
    )
    ep = server.episode
    server.operator_alive = lambda: False
    buses.poll.select.side_effect = InterruptedError
    try:
        with pytest.raises(InterruptedError):
            server._run()
        assert ep.ending and ep.operator_ended
        assert ep.guard.phase == "holding"
        assert ep.guard.termination["reason"] == "operator console lost"
    finally:
        ep.finish()
        server.http.server_close()


def test_operator_stop_watcher_without_fault(monkeypatch, tmp_path):
    monkeypatch.setenv("RIG_COLLECT_DIR", str(tmp_path))
    from mrrobo.harbor import rig_watch

    container = "c" * 64
    monkeypatch.setenv("RIG_ADMIN_TOKEN", "token")
    status = {"termination": None, "operator_ended": True, "task_ended": True}
    monkeypatch.setattr(
        rig_watch, "local_request", Mock(return_value=(200, json.dumps(status)))
    )
    monkeypatch.setattr(
        rig_watch.subprocess, "check_output", Mock(return_value=container)
    )
    stop = Mock()
    monkeypatch.setattr(rig_watch.subprocess, "run", stop)
    rig_watch.watch("docker", container, "one")
    assert (tmp_path / "agent-ended").is_file()
    assert stop.call_args.args[0][-1] == container


def test_bare_command_uses_review_task(monkeypatch, tmp_path):
    from mrrobo import cli

    monkeypatch.setenv("MRROBO_TASK", str(tmp_path))
    open_ui = Mock()
    monkeypatch.setattr(console, "main", open_ui)
    cli.main([])
    open_ui.assert_called_once_with([str(tmp_path)])


def test_empty_model_opens_review(monkeypatch, tmp_path):
    (tmp_path / "task.toml").touch()
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.setattr(console.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(console.sys.stdout, "isatty", lambda: True)
    wrapper = Mock()
    monkeypatch.setattr(console.curses, "wrapper", wrapper)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    console.main([str(tmp_path), "-m", ""])
    assert wrapper.call_args.args[2] == ["-a", console.harness.NATIVE]


def test_task_picker_reviews_without_launch(tmp_path, monkeypatch):
    first, second = tmp_path / "physical/first", tmp_path / "physical/second"
    generate(first, "rig-real")
    generate(second, "rig-real", "lift-tube")
    generate(tmp_path / "direct", "rig-direct")
    monkeypatch.setattr(console, "TASK_ROOT", tmp_path)
    assert [p for p, _ in console.task_choices(first)] == [first, second]
    screen = Mock()
    screen.getmaxyx.return_value = (24, 80)
    for attr in ("raw", "set_escdelay", "has_colors"):
        monkeypatch.setattr(console.curses, attr, lambda *a: False)
    keys = iter(["T", console.curses.KEY_DOWN, "enter", "t", "esc", "quit"])
    monkeypatch.setattr(console, "keypress", lambda _: next(keys))
    start = Mock()
    monkeypatch.setattr(console, "Trial", start)
    console.run(screen, first, [], ["-a", "terminus-2"])
    start.assert_not_called()
    assert any(
        "Lift the green-capped tube" in c.args[2] for c in screen.addnstr.call_args_list
    )


def test_create_edit_cancel_and_review(tmp_path, monkeypatch):
    from mrrobo.harbor.physical_prompt import render

    source = tmp_path / "lift"
    generate(source, "rig-real", "lift-tube")
    monkeypatch.setattr(console, "TASK_ROOT", tmp_path)
    screen = Mock()
    screen.getmaxyx.return_value = (24, 80)
    for attr in ("raw", "set_escdelay", "has_colors"):
        monkeypatch.setattr(console.curses, attr, lambda *a: False)
    keys = iter(
        [
            "t",
            "a",
            *"my_task",
            "enter",
            *"Lift a block",
            19,
            "t",
            "e",
            *".",
            "enter",
            *"Use the left gripper.",
            19,
            "t",
            "e",
            21,
            *"discard",
            "esc",
            "esc",
            "quit",
        ]
    )
    monkeypatch.setattr(console, "keypress", lambda _: next(keys))
    start = Mock()
    monkeypatch.setattr(console, "Trial", start)
    console.run(screen, source, [], ["-a", "terminus-2"])
    start.assert_not_called()
    task = tmp_path / "my_task"
    assert console.verify_sources(task) == "rig-real"
    assert (task / "instruction.md").read_text() == render(
        "Lift a block.\nUse the left gripper."
    )
    assert (
        "Your task: Lift the green-capped tube"
        in (source / "instruction.md").read_text()
    )
    assert 'rig_task = "my_task"' in (task / "task.toml").read_text()


def test_invalid_task_edits_leave_original_intact(tmp_path):
    from mrrobo.harbor.task_editor import save

    source = tmp_path / "existing"
    generate(source, "rig-real")
    original = (source / "instruction.md").read_text()
    for name in ("../outside", "", "existing"):
        with pytest.raises(ValueError):
            save(tmp_path, source, original, name, "Test")
    with pytest.raises(ValueError):
        save(tmp_path, source, original, None, "   ")
    with pytest.raises(ValueError):
        save(tmp_path, source, "outdated", None, "Test")
    assert (source / "instruction.md").read_text() == original


def test_backend_switches_filter_tasks_without_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    real = tmp_path / "physical" / "sample"
    generate(real, "rig-real")
    monkeypatch.setattr(console, "TASK_ROOT", tmp_path)
    screen = Mock()
    screen.getmaxyx.return_value = (24, 100)
    for attr in ("raw", "set_escdelay", "has_colors"):
        monkeypatch.setattr(console.curses, attr, lambda *a: False)
    keys = iter(
        [
            "B",
            "j",
            "enter",
            "t",
            "a",
            "e",
            "esc",
            "b",
            "j",
            "enter",
            "t",
            "a",
            "e",
            "esc",
            "b",
            "k",
            "k",
            "enter",
            "quit",
        ]
    )
    monkeypatch.setattr(console, "keypress", lambda _: next(keys))
    start = Mock()
    monkeypatch.setattr(console, "Trial", start)
    console.run(screen, real, [], ["-a", "terminus-2"])
    start.assert_not_called()
    output = [c.args[2] for c in screen.addnstr.call_args_list]
    assert any("1 / 4" in line and "Isaac simulation" in line for line in output)
    assert any("1 / 19" in line and "Inspect Robots" in line for line in output)
    assert any("MrRobo policy proxy" in line for line in output)
    assert len(console.task_choices(real)) == 1
    assert not any("A add" in line for line in output)


def test_inspect_launch_is_host_only(monkeypatch, tmp_path):
    from mrrobo.harbor import rig_launch

    backend = console.backends
    task = backend.INSPECT_ROOT / "banana_on_plate"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RIG_ADMIN_TOKEN", "secret")
    monkeypatch.setenv("MRROBO_ORACLE", "1")
    popen = Mock()
    monkeypatch.setattr(console.subprocess, "Popen", popen)
    monkeypatch.setattr(console.threading, "Thread", Mock())
    trial = console.Trial(task, ["-a", "terminus-2", "-m", "unused"], "inspect-robots")
    trial.dispatch("p")
    assert trial.socket is None and not trial.pending
    command = popen.call_args.args[0]
    assert "unused" not in command and backend.ADAPTER in command
    assert "RIG_ADMIN_TOKEN" not in popen.call_args.kwargs["env"]
    monkeypatch.setattr(
        rig_launch.subprocess, "check_output", Mock(return_value="0.30.0")
    )
    run = Mock()
    monkeypatch.setattr(rig_launch.subprocess, "run", run)
    rig_launch.main("hardware", str(task), *command[5:], expected="inspect-robots")
    argv = run.call_args.args[0]
    assert argv[:2] == ["harbor", "run"] and "auto_mounting=false" in argv
    assert run.call_args.kwargs["env"]["MRROBO_ORACLE"] == "0"
    with pytest.raises(ValueError, match="backend changed"):
        rig_launch.main("hardware", str(task), expected="rig-sim")
    run.assert_called_once()


def test_inspect_activity_and_score(tmp_path):
    from mrrobo.harbor.agent import _record_turn

    trace = tmp_path / "operator.json"
    reply = {
        "choices": [
            {
                "message": {
                    "content": "Picking up",
                    "tool_calls": [
                        {"function": {"name": "move_to", "arguments": '{"x":1}'}}
                    ],
                }
            }
        ]
    }
    _record_turn(trace, [], json.dumps(reply).encode())
    assert list(console.transcript(json.loads(trace.read_text())["steps"])) == [
        ("Agent", "Picking up"),
        ("Tool  /  move_to", '{"x":1}'),
    ]
    out = tmp_path / "episode"
    out.mkdir()
    (out / "result.json").write_text('{"verifier_result":{"rewards":{"reward":1}}}')
    assert console.backends.result(tmp_path) == "reward 1"


def test_physical_catalog_is_independent_of_simulation(tmp_path):
    from mrrobo.harbor.physical_tasks import PROMPTS, initialize, inspect_scene
    from mrrobo.harbor.task_editor import save
    from mrrobo.rigd.scene import TASKS

    for name in TASKS:
        with pytest.raises(ValueError, match="instruction"):
            generate(tmp_path / name, "rig-real", name)
    root = tmp_path / "physical"
    task = initialize(root)
    assert {p.name for p in root.iterdir()} == set(PROMPTS)
    original = (task / "instruction.md").read_text()
    save(root, task, original, None, "Edited instructions")
    assert initialize(root) == task
    assert inspect_scene(task).instruction == "Edited instructions"
    for path in (task / "environment").rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert b"vr-leader-bench" not in data
            assert all(prompt.encode() not in data for prompt in PROMPTS.values())


@pytest.mark.parametrize("mode", ["inspect-real", "rig-real"])
def test_attended_control_is_private_and_automatic(mode, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for key in ("RIG_ADMIN_TOKEN", "RIG_OPERATOR_PRESENT", "RIG_CALIBRATION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(console.bench_devices, "launch_env", lambda mode: {})
    popen = Mock()
    monkeypatch.setattr(console.subprocess, "Popen", popen)
    monkeypatch.setattr(console.threading, "Thread", Mock())
    request = Mock(return_value=(200, "{}"))
    monkeypatch.setattr(console, "local_request", request)
    tokens = set()
    for _ in range(2):
        trial = console.Trial(tmp_path, ["-a", "terminus-2"], mode)
        env = popen.call_args.kwargs["env"]
        assert env["RIG_OPERATOR_PRESENT"] == "yes"
        assert env["RIG_BENCH_PRESET"] == "confirmed"
        assert "RIG_CALIBRATION" not in env
        token = env["RIG_ADMIN_TOKEN"]
        assert len(token) == 64 and token not in str(popen.call_args.args)
        tokens.add(token)
        trial.request("safety")
        assert request.call_args.args[-1] == token
        assert "RIG_ADMIN_TOKEN" not in console.os.environ
        assert "RIG_OPERATOR_PRESENT" not in console.os.environ
        trial.socket.parent.rmdir()
    assert len(tokens) == 2


@pytest.mark.parametrize("key", ["y", "n"])
def test_grade_waits_for_recovery_and_sends_once(key, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(console.bench_devices, "launch_env", lambda mode: {})
    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(console.subprocess, "Popen", Mock(return_value=proc))
    monkeypatch.setattr(console.threading, "Thread", Mock())
    trial = console.Trial(tmp_path, [], "inspect-real")
    trial.socket.parent.rmdir()
    trial.request = Mock(return_value={"reward": int(key == "y")})
    monkeypatch.setattr(
        console.threading,
        "Thread",
        lambda target, args, daemon: SimpleNamespace(start=lambda: target(*args)),
    )
    trial.status = {"phase": "running"}
    trial.dispatch(key)
    assert not trial.queued_grade and "Space" in trial.notice
    trial.status = {"phase": "holding", "recovered": False}
    trial.dispatch("n")
    trial.dispatch(key)
    assert trial.queued_grade == key
    trial.request.assert_not_called()
    trial.dispatch("p")
    for phase in ("parking", "confirming"):
        trial.updates.put(
            ("status", {"phase": phase, "recovered": False, "graded": False})
        )
        trial.refresh()
    trial.request.assert_called_once_with("park", {})
    trial.updates.put(
        ("status", {"phase": "stopped", "recovered": True, "graded": False})
    )
    trial.refresh()
    trial.refresh()
    trial.dispatch(key)
    assert trial.graded and trial.reward == int(key == "y")
    assert trial.request.call_count == 2
    trial.request.assert_called_with("judge", {"success": key == "y"})


def test_physical_prompt_review_and_lock(tmp_path):
    from mrrobo.harbor import physical_prompt
    from mrrobo.harbor.physical_tasks import inspect_scene

    task = tmp_path / "test"
    text = "Pick up [red].\nKeep [the left arm can channel] and [/dev/video0] literal."
    generate(task, "rig-real", "test", instruction=text)
    path = task / "instruction.md"
    prompt = path.read_text()
    expected = physical_prompt.TEMPLATE.read_text(encoding="utf-8")
    expected = expected.replace("[the left arm can channel]", "can0")
    expected = expected.replace("[the right arm can channel]", "can1")
    for device in ("/dev/video0", "/dev/video2", "/dev/video4"):
        expected = expected.replace(f"[{device}]", device)
        assert f": {device}\n" in prompt
    assert prompt == expected.replace("[task text goes here]", text)
    assert prompt.startswith(f"Your task: {text}\n")
    assert prompt.count("IMPORTANT:") == 1
    assert "0.02 rad off" not in prompt
    assert physical_prompt.task_text(prompt) == text
    assert inspect_scene(task).instruction == text
    _, sections = console.preview(task, ["-a", console.harness.NATIVE])
    assert dict(sections)["Physical Rigd prompt v1.1"] == prompt
    assert "/opt/ready.sh" not in dict(sections)
    assert "/opt/preflight.py" not in dict(sections)
    assert console.harness.GUIDE not in str(sections)
    assert sum(prompt in body for _, body in sections) == 1
    path.write_text(prompt.replace("channel can1", "channel can2"))
    with pytest.raises(ValueError, match="prompt"):
        console.verify_sources(task)
    path.write_text(prompt)
    metadata = task / "task.toml"
    metadata.write_text(
        metadata.read_text().replace('prompt_version = "1.1"', 'prompt_version = 1')
    )
    with pytest.raises(ValueError, match="version"):
        console.verify_sources(task)


@pytest.mark.parametrize("acknowledged", [True, False])
def test_success_immediately_after_manual_stop(tmp_path, monkeypatch, acknowledged):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(console.bench_devices, "launch_env", lambda mode: {})
    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(console.subprocess, "Popen", Mock(return_value=proc))
    monkeypatch.setattr(console.threading, "Thread", Mock())
    trial = console.Trial(tmp_path, [], "inspect-real")
    trial.socket.touch()
    try:
        trial.request = Mock(side_effect=[{}, OSError("offline"), {"reward": 1}])
        monkeypatch.setattr(
            console.threading, "Thread",
            lambda target, args, daemon: SimpleNamespace(start=lambda: target(*args)),
        )
        trial.status = {"phase": "running"}
        trial.dispatch("disable")
        if acknowledged:
            trial.refresh()
        trial.dispatch("y")
        trial.refresh()
        assert trial.queued_grade == "y"
        trial.request.assert_called_once_with("estop", {})
        for _ in range(2):
            trial.updates.put(("status", {"phase": "stopped", "recovered": True, "graded": False}))
            trial.refresh()
            trial.refresh()
        assert trial.graded and trial.reward == 1
        assert not trial.queued_grade
        trial.request.assert_called_with("judge", {"success": True})
    finally:
        trial.socket.unlink()
        trial.socket.parent.rmdir()
