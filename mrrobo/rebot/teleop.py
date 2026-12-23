"""Public interface for local DROID clients. No Isaac imports in the client."""

import os
import subprocess
from multiprocessing import Pipe
from pathlib import Path

from mrrobo.rigd.geometry import LIMITS

from .calibration import LAYOUT, VIEWS

VERSION = 1


def catalog(root: Path):
    from mrrobo.tasks import droid

    tasks = {}
    for source, description in sorted(droid.native_tasks(root) + droid.own_tasks(), key=lambda item: item[0].stem):
        name = source.stem
        split = "eval" if name in droid.HELD_OUT else "train"
        tasks[name] = droid.agent_spec(root, source, description, split)
    return tasks


class Simulator:
    """Catalog, preview geometry and episode launcher for a single Arena checkout."""

    layout = LAYOUT
    arm_limits = LIMITS[:-1]
    views = VIEWS

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.python = self.root / ".venv/bin/python"
        self.tasks = catalog(self.root)

    def start(self, task, seed):
        if task not in self.tasks:
            raise ValueError(f"Unknown DROID task {task!r}")
        return Episode(self.root, self.python, task, seed)


class Episode:
    """The only IPC peer is our own child, using the Arena Python interpreter."""

    def __init__(self, root, python, task, seed):
        self.pipe, child = Pipe()
        env = dict(os.environ, ARENA_ROOT=str(root))
        for asset in ("REBOT_URDF", "REBOT_USD"):
            if env.get(asset):
                env[asset] = str(Path(env[asset]).expanduser().resolve())
        package = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (package, env.get("PYTHONPATH"))))
        try:
            with child:
                self.process = subprocess.Popen(
                    [str(python), "-u", "-m", "mrrobo.rebot.teleop_worker",
                     str(child.fileno()), task, str(seed)],
                    pass_fds=(child.fileno(),), cwd=root, env=env,
                )
        except OSError:
            self.pipe.close()
            raise

    def send(self, command):
        self.pipe.send({**command, "version": VERSION})

    def poll(self):
        return self.pipe.poll()

    def recv(self):
        frame = self.pipe.recv()
        if frame.pop("version", None) != VERSION:
            raise OSError("Incompatible DROID worker")
        return frame

    def close(self):
        self.pipe.close()
        try:
            self.process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
