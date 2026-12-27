from pathlib import Path

from mrrobo import paths


def test_defaults_hang_off_one_root(monkeypatch, tmp_path):
    for var in ("MRROBO_ROOT", "ARENA_ROOT", "MRROBO_ARENA_PYTHON", "MRROBO_WORKER_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(paths, "CHECKOUT", tmp_path / "MrRobo" / ".claude" / "worktrees" / "wt")
    assert paths.repo() == tmp_path / "MrRobo"
    assert paths.root() == tmp_path
    assert paths.arena_python() == str(tmp_path / "IsaacLab-Arena" / ".venv" / "bin" / "python")
    assert paths.worker_home() is None


def test_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("MRROBO_ROOT", str(tmp_path))
    monkeypatch.setenv("MRROBO_WORKER_HOME", "/w")
    assert paths.arena_root() == tmp_path / "IsaacLab-Arena"
    monkeypatch.setenv("ARENA_ROOT", "/a")
    assert paths.arena_python() == str(Path("/a/.venv/bin/python"))
    monkeypatch.setenv("MRROBO_ARENA_PYTHON", "/p")
    assert paths.arena_python() == "/p" and paths.worker_home() == "/w"
