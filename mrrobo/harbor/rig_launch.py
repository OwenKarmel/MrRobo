"""Admit one local Rigd trial and retain camera leases through engine cleanup."""

from __future__ import annotations

import fcntl
import os
import re
import secrets
import stat
import subprocess
import sys
import time
import tomllib
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

from mrrobo.harbor.isolation import require
from mrrobo.harbor.recipes import verify_sources

# The host agent and its settings are trusted. Treat anything sent to an
# installed guest agent as public. Never forward task or topology overrides.
_FLAGS = {"--force-build", "--delete", "--debug", "--quiet"}
_VALUES = {
    "-a", "--agent", "-m", "--model", "--ae", "--agent-env", "--ak", "--agent-kwarg",
    "-o", "--jobs-dir", "--job-name", "--cpus", "--memory", "--timeout-multiplier",
    "-e", "--env", "-n", "-k", "--override-gpus", "--max-retries", "-r",
}


def options(argv: list[str]) -> tuple[str, list[str]]:
    engine = os.getenv("RIG_ENGINE", "docker")
    remaining = iter(argv)
    passed = []
    model_selected = False
    for token in remaining:
        option, equal, value = token.partition("=")
        if token in _FLAGS:
            if token in {"--debug", "--quiet"}:
                passed.append(token)
            continue
        require(option in _VALUES, f"unsupported Harbor option {option}")
        if not equal:
            value = next(remaining, "")
        require(bool(value) and not value.startswith("-"), f"invalid value for {option}")
        if option in ("-m", "--model"):
            # Harbor expands repeated model choices into separate trials
            # even when both concurrency and attempts are set to one.
            require(not model_selected, "one model per lease")
            model_selected = True
        if option in ("-e", "--env"):
            engine = value
        elif option in ("-n", "-k"):
            require(value == "1", "one trial per lease")
        elif option in ("--override-gpus", "--max-retries", "-r"):
            require(value == "0", f"{option} must be zero")
        else:
            passed.extend([option, value])
    require(engine in ("docker", "podman"), "expected Docker or Podman")
    return engine, [
        *passed, "--force-build", "--delete", "--max-retries", "0",
        "--ek", "auto_mounting=false", "--override-gpus", "0",
    ]


def _video(path: str) -> tuple[Path, int]:
    node = Path(path).resolve(strict=True)
    info = node.stat()
    require(bool(re.fullmatch(r"/dev/video[0-9]+", str(node))) and stat.S_ISCHR(info.st_mode)
            and os.major(info.st_rdev) == 81, "expected video device")
    return node, info.st_rdev


def _reserve(stack: ExitStack, root: Path, device: int):
    path = root / f"{os.major(device):x}-{os.minor(device):x}"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    lock = stack.enter_context(os.fdopen(fd, "r+"))
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(not lock.read(), f"uncleared camera lease {path}")
    return lock


def _loopback(node: Path) -> bool:
    output = subprocess.check_output(["v4l2-ctl", "-d", str(node), "-D"], text=True, timeout=5)
    return "v4l2 loopback" in output.lower()


def _virtual_nodes():
    virtual = Path("/sys/devices/virtual/video4linux")
    return sorted(
        (p for p in virtual.glob("video*") if p.name[5:].isdigit()),
        key=lambda p: int(p.name[5:]),
    )


def ensure_camera_pool(env):
    """Provision a cold host after attendance and sudo authorization."""
    configured = env.get("RIG_CAMERA_POOL", "").strip()
    if _virtual_nodes() or Path("/sys/module/v4l2loopback").exists():
        # Never unload an active driver or redirect an existing assignment.
        return camera_pool(env)

    def available(number):
        return not (Path(f"/dev/video{number}").is_symlink()
                    or Path(f"/dev/video{number}").exists()
                    or Path(f"/sys/class/video4linux/video{number}").exists())

    if configured:
        # Only recreate a single explicit numeric triple. Custom pools are
        # managed externally and validated by the normal lease checks.
        if not re.fullmatch(r"/dev/video(0|[1-9][0-9]{0,2})(,/dev/video(0|[1-9][0-9]{0,2})){2}", configured):
            return camera_pool(env)
        numbers = [int(path.removeprefix("/dev/video")) for path in configured.split(",")]
        require(len(set(numbers)) == 3 and all(n < 256 and available(n) for n in numbers),
                "Configured virtual camera numbers are in use or invalid")
    else:
        numbers = []
        for n in range(12, 256, 2):
            if available(n):
                numbers.append(n)
                if len(numbers) == 3:
                    break
        require(len(numbers) == 3, "No free video numbers for three virtual cameras")

    command = [
        "/usr/sbin/modprobe", "v4l2loopback", "devices=3",
        "video_nr=" + ",".join(map(str, numbers)), "exclusive_caps=1,1,1",
        "card_label=C270 HD WEBCAM,C270 HD WEBCAM,C270 HD WEBCAM",
    ]
    if os.geteuid() != 0:
        command[:0] = ["/usr/bin/sudo", "-n", "--"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Virtual camera setup failed · {exc}") from exc
    require(result.returncode == 0,
            "Cannot load v4l2loopback · " + (result.stderr.strip() or "check sudo and the installed module"))
    expected = [f"/dev/video{n}" for n in numbers]
    deadline = time.monotonic() + 5
    while True:
        nodes = {node.name for node in _virtual_nodes()}
        if all(
            Path(path).name in nodes and Path(path).is_char_device()
            and os.access(path, os.R_OK | os.W_OK)
            for path in expected
        ):
            return camera_pool(env)
        require(time.monotonic() < deadline, "Virtual cameras missing or inaccessible · " + ", ".join(expected))
        time.sleep(0.1)


def camera_pool(env):
    """Prefer assigned triples. Never infer a pool from physical webcams."""
    configured = env.get("RIG_CAMERA_POOL", "").strip()
    if configured:
        return [triple.split(",") for triple in configured.split()]
    nodes = _virtual_nodes()
    if len(nodes) != 3:
        raise ValueError(
            f"Need 3 virtual cameras (found {len(nodes)}). "
            "Load v4l2loopback or set RIG_CAMERA_POOL to an assigned triple."
        )
    # The lease still checks device identities and the V4L2 driver.
    return [[f"/dev/{node.name}" for node in nodes]]


@contextmanager
def cameras(env: dict, direct: bool):
    """Lock by device identity. Keep a durable marker until teardown is confirmed."""
    if direct:
        choices = [[env[k] for k in ("RIG_TOP", "RIG_LEFT", "RIG_RIGHT")]]
    else:
        choices = camera_pool(env)
    root = Path(env.get("RIG_CAMERA_LOCK_DIR", "/run/lock/rigd"))
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    problems = []
    for triple in choices:
        with ExitStack() as stack:
            try:
                require(len(triple) == 3, "expected a triple of video devices")
                devices = [_video(path) for path in triple]
                require(len({dev for _, dev in devices}) == 3, "duplicate camera")
                locks = [_reserve(stack, root, dev) for _, dev in devices]
                require(direct or all(_loopback(node) for node, _ in devices), "expected loopback devices")
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                problems.append(str(exc))
                continue
            for key, (node, _) in zip(("TOP", "LEFT", "RIGHT"), devices, strict=True):
                env[f"RIG_CAM_{key}"] = str(node)
            for lock in locks:
                lock.write(env["RIG_TRIAL"] + "\n")
                lock.flush()
                os.fsync(lock.fileno())
            # Interrupted trials leave the marker for operator review. Harbor
            # may warn and continue after a failed Compose teardown.
            yield
            label = "label=mrrobo.trial=" + env["RIG_TRIAL"]
            containers = subprocess.check_output([env["RIG_ENGINE"], "ps", "-aq", "--filter", label], timeout=30)
            require(not containers.strip(), "camera lease retained until containers are removed")
            for lock in locks:
                lock.truncate(0)
            return
    raise RuntimeError(f"No suitable free camera triple ({', '.join(problems)})")


def main(hardware: str, path: str, *args: str, expected: str | None = None) -> None:
    engine, flags = options(list(args))
    task = Path(path).absolute()
    mode = verify_sources(task)
    if expected is not None:
        require(mode == expected and mode in ("rig-real", "rig-sim", "inspect-robots"), "backend changed since review")
    else:
        require(mode.startswith("rig-"), "expected a generated Rigd task")
    version = subprocess.check_output(["harbor", "--version"], text=True).strip()
    require(version == "0.30.0", "expected Harbor 0.30.0")
    trial = uuid4().hex
    env = dict(os.environ, HARBOR_VERSION=version, RIG_ENGINE=engine, RIG_TRIAL=trial)
    logs = Path(env.get("RIG_LOG", "runs/rigd")).resolve()
    if mode == "inspect-robots":
        env["MRROBO_ORACLE"] = "0"
        subprocess.run(["harbor", "run", "-p", str(task), "-e", engine, *flags, "-n", "1", "-k", "1"],
                       env=env, check=True)
        return
    if mode == "rig-real":
        from .bench_devices import launch_env

        env.update(launch_env(mode))
    if mode in {"rig-real", "rig-direct"}:
        metadata = tomllib.loads((task / "task.toml").read_text())["metadata"]
        env["RIG_TASK"] = metadata["rig_task"]
        logs.mkdir(parents=True, exist_ok=True)
        command = [hardware, str(task), *flags]
    else:
        logs = logs / trial
        logs.mkdir(parents=True, mode=0o700)
        env["RIG_ADMIN_TOKEN"] = env.get("RIG_ADMIN_TOKEN") or secrets.token_hex(32)
        command = ["harbor", "run", "-p", str(task), "-e", engine, *flags, "-n", "1", "-k", "1"]
    env["RIG_LOG"] = str(logs)
    with ExitStack() as stack:
        if "RIG_CAM_TOP" in (task / "environment/docker-compose.yaml").read_text():
            stack.enter_context(cameras(env, direct=mode == "rig-direct"))
        try:
            subprocess.run(command, env=env, check=True)
        except subprocess.CalledProcessError:
            # A confirmed operator quit ends rigd before Harbor. Still run
            # the lease's independent container check before clearing it.
            if not (mode == "rig-real" and env.get("RIG_CONTROL_DIR")
                    and (Path(env["RIG_CONTROL_DIR"]) / "disabled").is_file()):
                raise


if __name__ == "__main__":
    main(*sys.argv[1:])
