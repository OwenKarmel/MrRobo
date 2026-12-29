"""Attended, host-only terminal for one guarded Harbor trial at a time."""

import curses
import http.client
import json
import os
import queue
import secrets
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from contextlib import ExitStack, suppress
from importlib.metadata import distribution
from pathlib import Path
from uuid import uuid4

from mrrobo.harbor import (
    backends,
    bench_devices,
    harness,
    model_ui,
    models,
    physical_prompt,
)
from mrrobo.harbor.recipes import verify_sources
from mrrobo.harbor.rig_launch import ensure_camera_pool, options
from mrrobo.rigd.client import local_request

ACTIONS = {
    " ": "hold",
    "p": "park",
    "esc": "cancel",
    "disable": "estop",
    "g": "release",
    "y": "judge",
    "n": "judge",
}


def preview(task, flags, backend=None):
    if backend == "inspect-real":
        from .physical_tasks import inspect_scene

        scene = inspect_scene(task)
        links, cameras = bench_devices.devices()
        return "Physical ReBot · MrRobo policy proxy", [
            ("Physical task", scene.instruction),
            (
                "Docker Compose",
                "Offline main and CPU Inspect containers. Only Inspect sees a private socket to Rigd, the task, layout and latest camera frames. The first build can take several minutes.",
            ),
            (
                "Worker image recipe",
                (backends.ROOT / "docker/inspect-physical.Dockerfile").read_text(),
            ),
            (
                "Before starting",
                "Stage the scene manually. Confirm the arm mapping, camera views, rest pose and independent stop. Enter opens attendance confirmation.",
            ),
            ("Left / right CAN", " / ".join(links)),
            ("Overview / left / right", "\n".join(cameras)),
            (
                "Policy",
                "MRROBO_BASE_URL receives live camera images and measured poses. Rigd guards motion. Grade after recovery.",
            ),
        ]
    mode = verify_sources(task)
    if mode not in backends.LABELS or mode != backends.mode_of(task):
        raise ValueError("Operator controls require a guarded rig-real task")
    agent = next(
        (flags[i + 1] for i, v in enumerate(flags) if v in ("-a", "--agent")),
        harness.NATIVE,
    )
    model = next(
        (flags[i + 1] for i, v in enumerate(flags) if v in ("-m", "--model")),
        "no model",
    )
    instruction = (task / "instruction.md").read_text()
    label = (
        f"Physical Rigd prompt v{physical_prompt.VERSION}"
        if mode == "rig-real"
        else "Task"
    )
    sections = [(label, instruction)]
    if mode == "inspect-robots":
        env = task / "environment"
        sections.extend(
            [
                (
                    "Policy · MrRobo proxy",
                    "MRROBO_BASE_URL (default http://127.0.0.1:8400/v1) selects the policy server. Its model is configured outside the console.",
                ),
                (
                    "Worker instructions",
                    "Inspect constructs the prompt at runtime with camera images, end-effector state and the move_to, sleep, done and give_up tools.",
                ),
                (
                    "/workspace/AGENTS.md · image recipe",
                    (env / "Dockerfile").read_text(),
                ),
                ("/opt/preflight.py", (env / "preflight.py").read_text()),
            ]
        )
        return "MrRobo policy proxy", sections
    for i, flag in enumerate(flags):
        if flag in ("--ak", "--agent-kwarg", "--ae", "--agent-env"):
            name, _, value = flags[i + 1].partition("=")
            if flag in ("--ae", "--agent-env") or any(
                part in name.lower()
                for part in ("key", "token", "secret", "password", "auth")
            ):
                value = "[hidden]"
            sections.append((f"{flag} {name}", value))
    if agent == harness.NATIVE:
        if mode != "rig-real":
            sections.append(
                ("Native agent · provider controls system instructions", harness.GUIDE)
            )
        agent = "Native"
    elif agent == "terminus-2":
        parser = "json"
        for i, flag in enumerate(flags):
            if flag in ("--ak", "--agent-kwarg") and flags[i + 1].startswith(
                "parser_name="
            ):
                parser = flags[i + 1].split("=", 1)[1]
        if parser not in ("json", "xml"):
            raise ValueError("Unknown Terminus parser")
        template = distribution("harbor").locate_file(
            f"harbor/agents/terminus_2/templates/terminus-{parser}-plain.txt"
        )
        sections.append(
            (
                "Agent instructions · initial user message, no separate system role",
                template.read_text().format(
                    instruction=instruction, terminal_state="[live at startup]"
                ),
            )
        )
    else:
        sections.append(
            (
                "System prompt",
                "Managed by the selected agent. Unavailable before launch.",
            )
        )
    for name, dest in (
        ("AGENTS.md", "/workspace/AGENTS.md"),
        ("ready.sh", "/opt/ready.sh"),
        ("preflight.py", "/opt/preflight.py"),
        ("Dockerfile", "Image and installed assets"),
    ):
        # Physical startup removes both scripts before the agent gets access.
        if mode == "rig-real" and name in {"ready.sh", "preflight.py"}:
            continue
        path = task / "environment" / name
        if path.exists():
            sections.append((dest, path.read_text()))
    if agent == "oracle":
        for path in sorted((task / "solution").rglob("*")):
            if path.is_file():
                sections.append((str(path.relative_to(task)), path.read_text()))
    if mode == "rig-sim":
        sections.append(("Scoring", "Automatic · Isaac simulation"))
        return f"{agent}  /  {model}", sections
    if bench_devices.saved():
        links, cameras = bench_devices.devices()
        sections.insert(1, ("Physical CAN · left / right", " / ".join(links)))
        sections.insert(2, ("Top / left / right cameras", "\n".join(cameras)))
    devices = [f"RIG_{kind}_{i}" for i in (0, 2, 4) for kind in ("ID", "PATH")]
    sections.append(
        ("Camera settings", "\n".join(f"{key}={os.getenv(key, '')}" for key in devices))
    )
    return f"{agent}  /  {model}", sections


def transcript(steps):
    for step in steps:
        if step["source"] != "agent":
            continue
        if step.get("message"):
            yield "Agent", str(step["message"])
        for call in step.get("tool_calls") or []:
            args = call["arguments"]
            code = (
                args.get("keystrokes", args.get("command"))
                if isinstance(args, dict)
                else None
            )
            yield (
                "Tool  /  " + call["function_name"],
                str(
                    code
                    or (
                        args
                        if isinstance(args, str)
                        else json.dumps(args, ensure_ascii=False)
                    )
                ),
            )
        for result in (step.get("observation") or {}).get("results", []):
            if result.get("content"):
                yield "Output", str(result["content"])[-4000:]


def watch_logs(job, stop, updates, trace=None):
    # Only read Harbor's host output. Never execute a reader inside main.
    stamp = None
    while not stop.is_set():
        try:
            files = sorted(
                job.glob("*/agent/trajectory*.json"), key=lambda p: p.stat().st_mtime_ns
            )
            if trace and trace.is_file():
                files.append(trace)
            current = [(p, p.stat().st_mtime_ns) for p in files]
            if files and current != stamp:
                sections = []
                for path in files:
                    if (
                        path.is_symlink()
                        or (path != trace and not path.resolve().is_relative_to(job))
                        or not path.is_file()
                    ):
                        continue
                    if path.stat().st_size <= 32_000_000:
                        sections.extend(
                            transcript(json.loads(path.read_bytes())["steps"])
                        )
                # Bound layout work on the key-reading thread even for very large output.
                recent = []
                budget = 120_000
                for label, body in reversed(sections[-300:]):
                    recent.append((label[:100], body[-budget:]))
                    budget -= len(body)
                    if budget <= 0:
                        break
                updates.put(("feed", recent[::-1]))
                stamp = current
        except (
            OSError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            RecursionError,
        ):
            pass  # Harbor rewrites its snapshot after each step.
        stop.wait(0.25)


class Trial:
    def __init__(self, task, args, mode, profile=None):
        root = Path("runs/console").resolve() / uuid4().hex
        root.mkdir(parents=True, mode=0o700)
        self.log = root / "launcher.log"
        self.socket = None
        self.score = ""
        env = dict(os.environ)
        env["PATH"] = (
            str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        )
        self.mode = mode
        trace = None
        use_sudo = mode in backends.PHYSICAL and os.geteuid() != 0
        env.pop("MRROBO_CONSOLE_TRACE", None)
        if mode in backends.PHYSICAL:
            env.update(bench_devices.launch_env(mode))
            self.token = os.environ.get("RIG_ADMIN_TOKEN") or secrets.token_hex(32)
            env.update(RIG_ADMIN_TOKEN=self.token, RIG_OPERATOR_PRESENT="yes")
            env.pop("RIG_BENCH_PRESET", None)
            if not env.get("RIG_CALIBRATION"):
                env["RIG_BENCH_PRESET"] = "confirmed"
            self.socket = (
                Path(tempfile.mkdtemp(prefix="rig-", dir="/tmp")) / "control.sock"
            )
            env.update(
                RIG_CONTROL_DIR=str(self.socket.parent),
                RIG_CONSOLE_PID=str(os.getpid()),
            )
        else:
            for name in list(env):
                if name.startswith("RIG_") and name not in (
                    "RIG_ENGINE",
                    "RIG_SEED",
                    "RIG_CAMERA_POOL",
                    "RIG_CAMERA_LOCK_DIR",
                ):
                    del env[name]
        if mode in backends.INSPECT:
            trace = root / "operator.json"
            if mode == "inspect-robots":
                env["MRROBO_CONSOLE_TRACE"] = str(trace)
        self.updates = queue.SimpleQueue()
        self.stop = threading.Event()
        self.status = {}
        self.graded = False
        self.end_accepted = False
        self.queued_grade = None
        self.reward = None
        self.feed = []
        self.pending = set()
        self.interrupt = None
        self.notice = (
            "Starting Inspect containers · first build may take several minutes"
            if mode == "inspect-real"
            else "Waiting for private control socket"
        )
        if not self.socket:
            self.notice = "Harbor · automated scoring"
            self.status = {"phase": "simulation"}
        self.bridge = None
        try:
            if (
                mode not in backends.INSPECT
                and harness.selected(args) == harness.NATIVE
            ):
                env["MRROBO_NATIVE_PROFILE"] = harness.prepare(args, profile)
                args = without_model(args)
            elif profile:
                from .model_bridge import Bridge

                if mode not in backends.INSPECT:
                    agent = next(
                        (
                            args[i + 1]
                            for i, k in enumerate(args)
                            if k in ("-a", "--agent")
                        ),
                        "terminus-2",
                    )
                    if agent != "terminus-2" or any(
                        k in args
                        for k in ("--ak", "--ae", "--agent-env", "--agent-kwarg")
                    ):
                        raise ValueError(
                            "Use Terminus 2 without agent overrides for saved profiles"
                        )
                    args = without_model(args)
                self.bridge = Bridge(
                    profile, lambda msg: self.updates.put(("notice", msg))
                )
                args = self.bridge.configure(mode, env, args)
            if use_sudo:
                # Keep this trial on the authorizing tty in its own process group.
                # Only the Docker client and network operations invoke sudo.
                env["PATH"] = (
                    str(backends.ROOT / "scripts/rigd-tools") + os.pathsep + env["PATH"]
                )
            with self.log.open("wb") as out:
                self.process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "mrrobo.harbor.backends",
                        mode,
                        str(task),
                        *backends.launch_args(mode, args),
                        "--jobs-dir",
                        str(root),
                        "--job-name",
                        "trial",
                    ],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    **(
                        {"process_group": 0}
                        if use_sudo
                        else {"start_new_session": True}
                    ),
                )
        except BaseException:
            if self.bridge:
                self.bridge.close()
            if self.socket:
                self.socket.parent.rmdir()
            raise
        threading.Thread(
            target=watch_logs,
            args=(root / "trial", self.stop, self.updates, trace),
            daemon=True,
        ).start()
        if self.socket:
            threading.Thread(target=self.poll, daemon=True).start()

    def close(self, deliberate=False):
        """Own only this launcher's new process group, never the user's shell."""
        if self.stop.is_set():
            return
        # Once disable is confirmed, let Harbor export a submitted grade
        # before a deliberate quit tears down the collector socket.
        if deliberate and self.socket and (
            getattr(self, "graded", False) or "judge" in getattr(self, "pending", ())
        ):
            with suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=15)
                self.refresh()
                return
        self.stop.set()
        if self.socket and not deliberate:
            # On an unexpected disconnect the controller monitors our pidfd.
            # Never signal a powered controller just because the terminal died.
            if self.bridge:
                self.bridge.close()
            return
        try:
            if self.socket and self.process.poll() is None:
                if (
                    getattr(self, "mode", None) == "inspect-real"
                    and not self.socket.exists()
                ):
                    # Revoke startup before a slow image build can finish.
                    self.socket.with_name("cancel-start").touch(mode=0o600)
                deadline = time.monotonic() + 5
                while self.process.poll() is None:
                    try:
                        local_request(
                            self.socket,
                            "POST",
                            "/estop",
                            {"quit": True},
                            self.token,
                            timeout=1,
                        )
                        break
                    except (OSError, RuntimeError, http.client.HTTPException):
                        if time.monotonic() >= deadline:
                            break
                        time.sleep(0.05)
                # A wedged launcher cannot veto an explicit quit. Only the
                # owner's positive acknowledgment counts as disabled.
                with suppress(subprocess.TimeoutExpired):
                    self.process.wait(timeout=8)
            stop_group(self.process, graceful=self.socket is None)
            if self.socket:
                self.socket.with_name("cancel-start").unlink(missing_ok=True)
                if self.socket.with_name("not-started").exists():
                    self.socket.with_name("not-started").unlink()
                    with suppress(OSError):
                        self.socket.parent.rmdir()
                    return
                check_quit(self.socket)
        finally:
            if self.bridge:
                self.bridge.close()

    def request(self, action, data=None):
        _, body = local_request(
            self.socket,
            "GET" if data is None else "POST",
            "/" + action,
            data,
            self.token,
        )
        return json.loads(body)

    def poll(self):
        while not self.stop.is_set():
            try:
                self.updates.put(("status", self.request("safety")))
            except (OSError, RuntimeError, http.client.HTTPException) as exc:
                self.updates.put(("offline", str(exc)))
            self.stop.wait(0.15)

    def dispatch(self, key):
        if self.socket is None:
            return
        action = ACTIONS[key]
        if action == "judge":
            if self.graded or action in self.pending:
                return
            if not self.status.get("recovered"):
                # A grade can arrive before the next status poll sees Ctrl+K.
                if (
                    self.end_accepted
                    or self.pending.intersection({"estop", "hold", "park"})
                    or self.status.get("phase") in (
                        "holding", "parking", "releasing", "disable", "confirming", "estop",
                    )
                ):
                    self.queued_grade = key
                else:
                    self.notice = (
                        "Wait for the task to end or press Space to hold before grading"
                    )
                return
            self.queued_grade = key
            if self.pending:
                return
        # A simultaneous park and cancel may reach the socket out of order.
        # Repeat the interrupt on acknowledgement so the motion cannot win.
        if action in ("cancel", "hold") and self.pending.intersection(
            {"park", "release"}
        ):
            self.interrupt = key
        if action in self.pending:
            return
        if self.pending and action not in ("hold", "cancel", "estop"):
            self.notice = "Wait for the previous command"
            return
        self.pending.add(action)
        threading.Thread(target=self.command, args=(key,), daemon=True).start()

    def command(self, key):
        action = ACTIONS[key]
        try:
            if action in ("estop", "hold", "cancel"):
                while not self.socket.exists() and not self.stop.wait(0.02):
                    pass
                if self.stop.is_set():
                    return
            result = self.request(
                action, {"success": key == "y"} if action == "judge" else {}
            )
            if action in ("estop", "hold", "park"):
                self.updates.put(("end_accepted", True))
            self.updates.put(("notice", f"{action} accepted"))
            if action == "judge":
                self.updates.put(("grade", result["reward"]))
        except (KeyError, OSError, RuntimeError, http.client.HTTPException) as exc:
            if action == "judge":
                # Wait for another status poll before retrying a lost response.
                self.updates.put(("grade_uncertain", None))
            self.updates.put(("notice", f"{action} failed · {exc}"))

        finally:
            self.updates.put(("done", action))

    def refresh(self):
        while not self.updates.empty():
            kind, value = self.updates.get()
            if kind == "done":
                self.pending.discard(value)
            elif kind == "grade_uncertain":
                self.status = {}
            elif kind == "end_accepted":
                self.end_accepted = True
            elif kind == "status":
                if not self.status:
                    self.notice = "Connected"
                self.status = value
                self.graded |= value["graded"]
                if value.get("reward") is not None:
                    self.reward = value["reward"]
            elif kind == "offline":
                if self.status or self.socket.exists():
                    self.notice = "Offline · " + value
                self.status = {}
            elif kind == "grade":
                self.graded = True
                self.reward = value
                self.notice = f"Recorded reward {value}"
            elif kind == "feed":
                self.feed = value
            else:
                self.notice = value
        if self.graded:
            self.queued_grade = None
        if not self.pending and self.interrupt is not None:
            key, self.interrupt = self.interrupt, None
            self.dispatch(key)
        if (
            self.queued_grade
            and self.status.get("recovered")
            and not self.pending
            and not self.stop.is_set()
            and self.process.poll() is None
        ):
            self.dispatch(self.queued_grade)
        if self.process.poll() is not None and not self.stop.is_set():
            self.stop.set()
            if self.bridge:
                self.bridge.close()
            if self.socket is None:
                self.score = backends.result(self.log.parent / "trial")
            elif not self.socket.exists():
                self.socket.parent.rmdir()


def stop_group(process, graceful=False):
    # The session leader may have exited before its workers.
    try:
        os.killpg(process.pid, signal.SIGINT if graceful else signal.SIGTERM)
        for _ in range(100 if graceful else 40):
            process.poll()
            os.killpg(process.pid, 0)
            time.sleep(0.05)
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=3)


def check_quit(address):
    marker = address.with_name("disabled")
    if not marker.exists():
        raise SystemExit(
            "Motor disable unconfirmed. Check the rig and independent stop immediately."
        )
    with suppress(OSError):
        marker.unlink()
        address.parent.rmdir()


def recover_controller(screen):
    """Offer an explicit stop for a controller holding after terminal loss."""
    for directory in Path("/tmp").glob("rig-*"):
        address = directory / "control.sock"
        try:
            info = directory.lstat()
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
                or not address.is_socket()
            ):
                continue
            token = (directory / "recover").read_text().strip()
        except OSError:
            continue
        paste = False
        while address.exists():
            screen.erase()
            width = max(1, screen.getmaxyx()[1] - 3)
            for i, line in enumerate(
                (
                    "MrRobo · Previous controller still active",
                    "Support both arms and the load. Disable may cause a drop.",
                    "Ctrl+Q disable and quit   Esc leave controller running",
                    str(address),
                )
            ):
                with suppress(curses.error):
                    screen.addnstr(i + 1, 1, line, width)
            screen.refresh()
            key = keypress(screen)
            if key in ("paste", "pasted"):
                paste = key == "paste"
            elif not paste and key == "esc":
                return True
            elif not paste and key == "quit":
                local_request(
                    address, "POST", "/estop", {"quit": True}, token, timeout=2
                )
                for _ in range(160):
                    if not address.exists():
                        check_quit(address)
                        return True
                    time.sleep(0.05)
                raise SystemExit("Controller shutdown unconfirmed. Check the rig.")
    return False


def menu_key(screen):
    key = keypress(screen)
    if key == "quit":
        raise SystemExit
    return key


def keypress(screen):
    try:
        key = screen.get_wch()
    except curses.error:
        return -1
    if isinstance(key, str):
        if key.isprintable():
            return key
        key = ord(key)
    # curses.raw() keeps Ctrl+Q available instead of using it for flow control.
    if key == 17:
        return "quit"
    if key == 11:
        return "disable"
    if key == 27:
        # Legacy terminals encode Alt as an ESC prefix. Consume unknown
        # sequences so their trailing letters cannot become operator actions.
        screen.timeout(30)
        following = screen.getch()
        screen.timeout(50)
        if following == -1:
            return "esc"
        if following == 17:
            return "quit"
        if following == 11:
            return "disable"
        if following == 91:
            seq = ""
            for _ in range(24):
                ch = screen.getch()
                if ch < 0:
                    break
                seq += chr(ch)
                if 64 <= ch <= 126:
                    break
            if seq in ("200~", "201~"):
                return "paste" if seq == "200~" else "pasted"
            if seq in ("113;5u", "27;5;113~", "113;7u", "27;7;113~"):
                return "quit"
            if seq in ("107;5u", "27;5;107~", "107;7u", "27;7;107~"):
                return "disable"
        return None
    if key in (10, 13, curses.KEY_ENTER):
        return "enter"
    return chr(key) if 32 <= key < 127 else key


def clean(text):
    return "".join(c if c.isprintable() else " " for c in text)


def lines(sections, width):
    rows = []
    wrap = textwrap.TextWrapper(width, replace_whitespace=False, break_on_hyphens=False)
    for label, body in sections:
        rows.append((1, "▸ " + clean(label)))
        for line in body.expandtabs(4).splitlines():
            line = clean(line)
            rows.extend((0, chunk) for chunk in (wrap.wrap(line) or [""]))
        rows.append((0, ""))
    return rows


TASK_ROOT = Path(__file__).resolve().parents[2] / "build/rig"


def task_choices(current, mode="rig-real"):
    """List generated tasks for one backend. Full source checks run on selection."""
    choices = []
    if mode == "inspect-real":
        mode = "rig-real"
    root = {
        "inspect-robots": backends.INSPECT_ROOT,
        "rig-real": TASK_ROOT / "physical",
    }.get(mode, TASK_ROOT)
    for path in dict.fromkeys(
        [current, *(p.parent for p in sorted(root.rglob("task.toml")))]
    ):
        try:
            if path.is_symlink() or backends.mode_of(path) != mode:
                continue
            prompt = (path / "instruction.md").read_text()
            if mode == "rig-real":
                prompt = physical_prompt.task_text(prompt)
            prompt = prompt.strip().splitlines()[0]
            label = path.relative_to(root) if path.is_relative_to(root) else path
            choices.append((path, f"{label}  ·  {prompt}"))
        except (OSError, ValueError, IndexError, KeyError, TypeError):
            continue
    return choices


def without_model(args):
    args = list(args)
    for flag in ("-m", "--model"):
        if flag in args:
            i = args.index(flag)
            del args[i : i + 2]
    return args


def review_inputs(task, flags, mode, profile):
    if mode not in backends.INSPECT and harness.selected(flags) == harness.NATIVE:
        _, sections = preview(task, flags, mode)
        try:
            p = harness.resolve(flags, profile)
        except ValueError as exc:
            return "Native / " + (profile.label if profile else "Select model"), [
                ("Agent", str(exc)),
                *sections,
            ]
        client = {
            "codex": "Codex",
            "claude": "Claude Code",
            "agy": "Antigravity",
            "gemini": "Gemini CLI",
        }[harness.CLIENTS[p.provider]]
        sections.insert(
            0,
            (
                "Native · " + client,
                "Task, robot instructions, terminal output and requested images → "
                + models.PROVIDERS[p.provider],
            ),
        )
        return client + "  /  " + p.label, sections
    if not profile:
        return preview(task, flags, mode)
    title, sections = preview(
        task, [*without_model(flags), "-m", profile.model or "default"], mode
    )
    if mode in backends.INSPECT:
        sections = [(k, v) for k, v in sections if not k.startswith("Policy")]
        title = "Inspect Robots"
    else:
        title = title.split("  /  ")[0]
    route = profile.url or models.PROVIDERS[profile.provider]
    scope = (
        "Live camera images, poses, task and tool history"
        if mode in backends.INSPECT
        else "Task and terminal conversation"
    )
    sections.insert(0, ("Model · " + profile.label, scope + " → " + route))
    if profile.provider in ("chatgpt", "google"):
        from .account_models import ACTION, INSTRUCTION

        sections.insert(
            1,
            (
                "Account client · additional instructions",
                INSTRUCTION
                + (ACTION if mode in backends.INSPECT else "")
                + " The provider CLI also applies its own instructions.",
            ),
        )
    return title + "  /  " + profile.label, sections


def authorize_rigd():
    if os.geteuid() == 0:
        return
    curses.def_prog_mode()
    curses.endwin()
    try:
        print(
            "Physical trials use sudo for Docker. Rigd also prepares virtual cameras and virtual CAN.",
            flush=True,
        )
        subprocess.run(["/usr/bin/sudo", "-v"], check=True)
        subprocess.run(
            [str(backends.ROOT / "scripts/rigd-tools/docker"), "info"],
            stdout=subprocess.DEVNULL,
            check=True,
            timeout=10,
        )
    except subprocess.SubprocessError as exc:
        raise ValueError(
            "Rigd needs sudo authorization and a running Docker daemon"
        ) from exc
    finally:
        curses.reset_prog_mode()
        curses.flushinp()


def confirm_attendance(screen, task, mode):
    layout = backends.bench_layout()
    preset = not os.getenv("RIG_CALIBRATION")
    rows = [
        ("PHYSICAL TRIAL  /  " + backends.LABELS[mode], str(task)),
        (
            "Built-in B601-RS preset" if preset else "Configured bench layout",
            (
                f"Base positions (m) {layout.bases}   Yaw (rad) {layout.yaw}\n"
                f"Expected motor rest (rad) {layout.rest}\n"
                "No collision detection or table workspace limits."
            ),
        ),
        (
            "Confirm before starting",
            (
                "I am at the bench with both arms in view and the independent stop within reach. "
                "Both arms are supported. The full path to rest and jaws are clear. "
                "I authorize parking from the current positions before agent control."
            ),
        ),
    ]
    if mode == "rig-real":
        rows.insert(
            2, ("Camera outputs", "Rigd will create three virtual cameras if missing.")
        )
    paste = False
    # Discard keys queued before the operator could see the confirmation.
    try:
        curses.flushinp()
    except curses.error:
        pass
    while True:
        height, width = screen.getmaxyx()
        screen.erase()
        body = lines(rows, max(1, width - 6))
        fits = height >= len(body) + 3 and width >= 48
        try:
            if fits:
                for i, (style, line) in enumerate(body):
                    screen.addnstr(
                        i + 1, 2, line, width - 4, curses.A_BOLD if style else 0
                    )
            hint = (
                "Y park then start    Esc cancel"
                if fits
                else "Enlarge terminal or Esc to cancel"
            )
            screen.addnstr(height - 2, 2, hint, max(1, width - 4), curses.A_BOLD)
        except curses.error:
            fits = False
        screen.refresh()
        key = keypress(screen)
        if key in ("paste", "pasted"):
            paste = key == "paste"
        elif not paste:
            if key == "quit":
                raise SystemExit
            if key in ("esc", "n", "N", 3, " "):
                return False
            if fits and key in ("y", "Y"):
                return True


def run(screen, task, args, flags):
    with ExitStack() as cleanup:
        return _run(screen, task, args, flags, cleanup)


def _run(screen, task, args, flags, cleanup):
    curses.raw()
    curses.set_escdelay(30)
    screen.timeout(50)
    if recover_controller(screen):
        return
    if curses.has_colors():
        curses.use_default_colors()
        for i, color in enumerate(
            (curses.COLOR_CYAN, curses.COLOR_YELLOW, curses.COLOR_GREEN), 1
        ):
            curses.init_pair(i, color, -1)
    mode = backends.mode_of(task)
    profile = None
    if not any(k in flags for k in ("-m", "--model")):
        try:
            _, profile = models.load()
        except model_ui.ERRORS as exc:
            raise SystemExit(
                "Invalid model profiles. Check " + str(models.config_file())
            ) from exc
    title, inputs = review_inputs(task, flags, mode, profile)
    remembered = {mode: task}
    picking_backend = False
    trial = None
    editing = None
    selected = 0
    choices = []
    error = ""
    review = True
    offset = 0
    paste = False
    cache = None
    while True:
        height, width = screen.getmaxyx()
        page = max(1, height - 8)
        physical = mode in backends.PHYSICAL
        inspect = mode in backends.INSPECT
        label = backends.LABELS[mode]
        phase = "REVIEW"
        notice = (
            error
            or "D devices   B backend   T tasks   "
            + ("M models   " if inspect else "M models   H harness   ")
            + ("Enter confirm" if physical else "Enter start")
            + "   ↑↓ scroll   Ctrl+Q quit"
        )
        if editing is not None:
            notice = "Model (Enter save, Esc cancel)  " + editing + "_"
        if trial:
            trial.refresh()
            phase = trial.status.get("phase", "connecting").upper()
            notice = trial.notice
            if phase in ("PREFLIGHT", "ALIGNING", "SETTLING"):
                notice = "Pre-task park · Esc or Space cancels · agent locked"
            if termination := trial.status.get("termination"):
                notice = "  ·  ".join(
                    filter(
                        None, (termination["reason"], termination.get("detail"), notice)
                    )
                )
            if trial.status.get("recovered") and not trial.graded:
                phase = "DISABLED · AWAITING GRADE"
            if physical and getattr(trial, "queued_grade", None) and "judge" not in trial.pending:
                grade = "Failure" if trial.queued_grade == "n" else "Success"
                hint = (
                    "P park or Ctrl+K disable with arms supported"
                    if phase == "HOLDING"
                    else "waiting for confirmed disable"
                )
                notice = f"{grade} queued · {hint} · Ctrl+Q discards grade · {notice}"
            if trial.graded:
                phase = "GRADED · TEARDOWN"
            if trial.stop.is_set():
                phase = (
                    "FINISHED" if trial.process.returncode == 0 else "LAUNCHER EXITED"
                )
                notice = (
                    (
                        "R reset   "
                        if not physical
                        or (trial.graded and not trial.process.returncode)
                        else ""
                    )
                    + "Ctrl+Q quit   "
                    + str(trial.log)
                )
                if physical and getattr(trial, "reward", None) is not None:
                    notice = f"Recorded reward {trial.reward} · {notice}"
                if not physical:
                    notice = f"{trial.score}   R review   Ctrl+Q quit"
        sections = inputs if review else trial.feed
        if cache is None or cache[0] is not sections or cache[1] != width:
            rows = lines(sections, max(1, width - 6))
            cache = (sections, width)
        end = max(0, len(rows) - page)
        start = end if offset is None else min(end, offset)
        screen.erase()

        def put(y, text, color=0, width=width):
            try:
                style = curses.color_pair(color) if curses.has_colors() else 0
                screen.addnstr(
                    y,
                    2,
                    clean(text),
                    max(1, width - 4),
                    style | (curses.A_BOLD if color else 0),
                )
            except curses.error:
                pass

        put(0, f"◆ MrRobo   /   {phase}    {title}", 3 if phase == "RUNNING" else 1)
        put(
            1,
            ("INPUTS" if review else "ACTIVITY")
            + f"   {start + 1}–{min(len(rows), start + page)} / {len(rows)}    "
            + (label + ("   Tab switch   End follow" if trial else "")),
            1,
        )
        if choices:
            heading = "BACKEND" if picking_backend else "TASKS"
            put(
                1,
                f"{heading}    {selected + 1} / {len(choices)}    {backends.LABELS[mode]}",
                1,
            )
            first = max(0, selected - page + 1)
            for i, (_, label) in enumerate(choices[first : first + page], first):
                put(
                    i - first + 3,
                    ("▸ " if i == selected else "  ") + label,
                    3 if i == selected else 0,
                )
            actions = "A add   E edit   " if physical and not picking_backend else ""
            put(height - 4, f"↑↓ choose   {actions}Enter review   Esc cancel", 2)
            if picking_backend:
                put(height - 3, backends.missing(choices[selected][0], args), 2)
                put(
                    height - 2,
                    "Operator grading · private controls"
                    if choices[selected][0] in backends.PHYSICAL
                    else "Automatic scoring · no physical controls",
                )
            else:
                put(height - 2, str(choices[selected][0]))
        elif not rows:
            put(3, "Waiting for agent steps …")
        else:
            for n, (color, line) in enumerate(rows[start : start + page]):
                put(n + 3, line, color)
        put(height - 5, "─" * width, 1)
        if not choices and not physical:
            put(height - 4, notice, 2)
            put(
                height - 3,
                "Simulation   ·   automatic scoring   ·   Ctrl+Q quit",
                1,
            )
            put(height - 2, str(trial.log) if trial else str(task))
            if not trial:
                put(height - 1, backends.missing(mode, args), 2)
        if not choices and physical:
            put(height - 4, notice, 2)
            put(
                height - 3,
                "Space hold   P park   Esc cancel park   Ctrl+K disable",
                2,
            )
            put(
                height - 2,
                "G open jaws   Y success   N failure   R reset   Ctrl+Q disable & quit",
            )
            put(
                height - 1,
                str(trial.socket)
                if trial
                else "Attend both arms · Keep independent physical stop available",
            )
        screen.refresh()
        key = keypress(screen)
        if key in ("paste", "pasted"):
            paste = key == "paste"
            continue
        if not paste and key == "quit":
            if trial and not trial.stop.is_set():
                with suppress(curses.error):
                    screen.erase()
                    screen.addnstr(
                        1,
                        1,
                        "Disabling motors and quitting …"
                        if physical
                        else "Stopping trial …",
                        max(1, width - 2),
                    )
                    screen.refresh()
                trial.close(deliberate=True)
            return
        if editing is not None:
            if not paste and key in ("esc", 3):
                editing = None
            elif not paste and key == "enter":
                if editing and not editing.startswith("-"):
                    index = next(
                        (i for i, arg in enumerate(args) if arg in ("-m", "--model")),
                        len(args),
                    )
                    args[index : index + 2] = ["-m", editing]
                    _, flags = options(args)
                    title, inputs = review_inputs(task, flags, mode, profile)
                    editing = None
            elif key in (8, 127, curses.KEY_BACKSPACE):
                editing = editing[:-1]
            elif (
                isinstance(key, str)
                and len(key) == 1
                and key != " "
                and len(editing) < 256
            ):
                editing += key
            continue
        if paste:
            continue
        if isinstance(key, str):
            key = key.lower()
        if choices:
            if key in (curses.KEY_UP, "k"):
                selected = max(0, selected - 1)
            elif key in (curses.KEY_DOWN, "j"):
                selected = min(len(choices) - 1, selected + 1)
            elif key in ("esc", 3):
                choices = []
            elif key == "enter" or (
                key in ("a", "e") and physical and not picking_backend
            ):
                candidate = choices[selected][0]
                target = mode
                try:
                    if picking_backend:
                        target = candidate
                        if target == "rig-sim":
                            backends.simulations(TASK_ROOT)
                        if target in backends.PHYSICAL:
                            from .physical_tasks import initialize

                            initialize(TASK_ROOT / "physical")
                        available = task_choices(remembered.get(target, task), target)
                        if not available:
                            raise ValueError(
                                "No tasks found for " + backends.LABELS[target]
                            )
                        candidate = available[0][0]
                    if key != "enter":
                        from .task_editor import edit

                        candidate = edit(
                            screen, candidate.parent, candidate, key == "a", menu_key
                        )
                        if candidate is None:
                            continue
                    title, inputs = review_inputs(candidate, flags, target, profile)
                except (OSError, ValueError, KeyError) as exc:
                    error = f"Cannot load task · {exc}"
                else:
                    task, offset, mode = candidate, 0, target
                    remembered[mode] = task
                choices = []
            continue
        if (
            key == "h"
            and not trial
            and not inspect
            and harness.selected(flags) in (harness.NATIVE, harness.TERMINUS)
        ):
            value = (
                harness.TERMINUS
                if harness.selected(flags) == harness.NATIVE
                else harness.NATIVE
            )
            try:
                harness.save(value)
            except OSError as exc:
                error = str(exc)
                continue
            for values in (args, flags):
                index = next(
                    (i for i, k in enumerate(values) if k in ("-a", "--agent")),
                    len(values),
                )
                values[index : index + 2] = ["-a", value]
            title, inputs = review_inputs(task, flags, mode, profile)
            error, offset = "", 0
            continue
        if key == "d" and not trial:
            from .diagnostics import show

            show(screen, menu_key, mode)
            title, inputs = review_inputs(task, flags, mode, profile)
            error = ""
            continue
        if key == "b" and not trial:
            choices = list(backends.LABELS.items())
            selected = list(backends.LABELS).index(mode)
            picking_backend, error = True, ""
            continue
        if key == "t" and not trial:
            picking_backend = False
            choices = task_choices(task, mode)
            selected = 0
            error = "" if choices else "No guarded tasks found"
            continue
        if not trial and (
            key == "m"
            or (
                key == "enter"
                and not inspect
                and not profile
                and harness.selected(flags) in (harness.NATIVE, harness.TERMINUS)
                and not any(a in flags for a in ("-m", "--model"))
            )
        ):
            try:
                selected_profile = model_ui.pick(screen, menu_key, profile, inspect)
                profile = (
                    None if selected_profile is model_ui.MANUAL else selected_profile
                )
                if selected_profile is model_ui.MANUAL:
                    editing = ""
                title, inputs = review_inputs(task, flags, mode, profile)
                offset, error = 0, ""
            except model_ui.ERRORS as exc:
                error = model_ui.describe(exc)
            continue
        if key in (curses.KEY_UP, curses.KEY_DOWN, curses.KEY_PPAGE, curses.KEY_NPAGE):
            delta = {
                curses.KEY_UP: -1,
                curses.KEY_DOWN: 1,
                curses.KEY_PPAGE: -page,
                curses.KEY_NPAGE: page,
            }[key]
            offset = min(end, max(0, start + delta))
        elif key == curses.KEY_HOME:
            offset = 0
        elif key == curses.KEY_END:
            offset = None
        elif key == 9 and trial:
            review = not review
            offset = 0 if review else None
        elif key == 3 and (not trial or trial.stop.is_set()):
            return
        elif key == "enter" and not trial:
            if review_inputs(task, flags, mode, profile) != (title, inputs):
                raise RuntimeError("Inputs changed during review")
            error = backends.missing(mode, args)
            if error:
                continue
            try:
                if physical:
                    if not confirm_attendance(screen, task, mode):
                        error = "Launch cancelled"
                        continue
                    if review_inputs(task, flags, mode, profile) != (title, inputs):
                        raise ValueError(
                            "Inputs changed during confirmation. Reopen the task."
                        )
                    if mode == "inspect-real":
                        from .inspect_real import check_devices

                        check_devices()
                    authorize_rigd()
                    if mode == "rig-real":
                        ensure_camera_pool(os.environ)
                trial = (
                    Trial(task, args, mode, profile)
                    if profile
                    else Trial(task, args, mode)
                )
            except model_ui.ERRORS as exc:
                reason = (
                    str(exc) if isinstance(exc, OSError) else model_ui.describe(exc)
                )
                error = ("Physical launch blocked · " if physical else "") + reason
                continue
            if not trial.stop.is_set():
                cleanup.callback(trial.close)
            review, offset = False, None
        elif physical and trial and not trial.stop.is_set() and key in ACTIONS:
            trial.dispatch(key)
        elif (
            key == "r"
            and trial
            and trial.stop.is_set()
            and (not physical or (trial.graded and trial.process.poll() == 0))
        ):
            title, inputs = review_inputs(task, flags, mode, profile)
            trial, review, offset = None, True, 0


def main(argv):
    task, *args = argv
    args = [
        item
        for arg in args
        for item in (
            arg.split("=", 1)
            if arg.startswith(("-m=", "--model=", "-a=", "--agent="))
            else [arg]
        )
    ]
    # An unset shell variable in -m "$MODEL" means no selection yet.
    for i, arg in enumerate(args):
        if arg in ("-m", "--model") and args[i + 1 : i + 2] == [""]:
            del args[i : i + 2]
            break
    if not any(arg in ("-a", "--agent") for arg in args):
        args.extend(["-a", harness.preference()])
    model = os.getenv("MODEL", "").strip()
    if model and not any(arg in ("-m", "--model") for arg in args):
        args.extend(["-m", model])
    try:
        _, flags = options(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if any(arg in flags for arg in ("-o", "--jobs-dir", "--job-name")):
        raise ValueError("The console assigns a fresh job directory per trial")
    if sum(arg in ("-a", "--agent") for arg in flags) > 1:
        raise ValueError("Choose a single agent")
    if not (Path(task) / "task.toml").is_file():
        raise SystemExit(
            f"No generated trial at {task}. Set MRROBO_TASK to a generated task directory."
        )
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise SystemExit("Use an interactive terminal for operator controls")

    def hangup(*_):
        raise SystemExit

    previous = signal.signal(signal.SIGHUP, hangup)
    sys.stdout.write("\033[?2004h")
    sys.stdout.flush()
    try:
        curses.wrapper(run, Path(task).absolute(), args, flags)
    finally:
        signal.signal(signal.SIGHUP, previous)
        with suppress(OSError):
            sys.stdout.write("\033[?2004l")
            sys.stdout.flush()
