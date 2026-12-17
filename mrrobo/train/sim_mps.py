"""A private NVIDIA MPS controller for one rollout GPU, scoped to a worker pool."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger("mrrobo.train")
_CONTROL = "nvidia-cuda-mps-control"


def device_uuid(index: int) -> str:
    """Resolve the physical CUDA device in PCI order before MPS remaps it to zero."""
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=pci.bus_id,uuid", "--format=csv,noheader"], text=True, timeout=10
    )
    devices = sorted(tuple(field.strip() for field in row.split(",")) for row in output.splitlines() if row.strip())
    if (
        not 0 <= index < len(devices)
        or any(len(row) != 2 or not row[1].startswith("GPU-") for row in devices)
        or len({row[0] for row in devices}) != len(devices)
    ):
        raise ValueError(f"Cannot resolve PCI device {index} to a unique NVIDIA GPU")
    return devices[index][1]


def _command(env, command, seconds):
    result = subprocess.run(
        [_CONTROL], input=command + "\n", text=True, capture_output=True, env=env, timeout=seconds,
    )
    return result.returncode == 0


def _shutdown(process, env):
    # Only address our own foreground controller through its private socket.
    if process.poll() is not None:
        return
    try:
        _command(env, "quit", 15)
        process.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        logger.warning("MPS controller did not exit on quit, stopping PID %d", process.pid)
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def controller(gpu: int, log_dir: Path):
    """Yield a worker-only environment. The policy and gradient processes never join MPS."""
    uuid = device_uuid(gpu)
    logs = log_dir / f"mps-g{gpu}"
    logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Unix socket addresses have a small fixed length. Do not use a potentially
    # long run directory or inherited TMPDIR for the control pipe.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mrrobo-mps-") as pipe:
        settings = {
            "CUDA_MPS_PIPE_DIRECTORY": pipe,
            "CUDA_MPS_LOG_DIRECTORY": str(logs.resolve()),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": uuid,
        }
        env = {**os.environ, **settings, "CUDA_VISIBLE_DEVICES": str(gpu)}
        path = logs / "control.log"
        with path.open("ab") as stream:
            process = subprocess.Popen([_CONTROL, "-f"], env=env, stdout=stream, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 10
                while True:
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"Could not start the MPS controller for GPU {gpu}. See {path}")
                    if _command(env, "get_server_list", 3):
                        break
                    time.sleep(0.1)
                logger.info("Isolated MPS controller on rollout GPU %d, PID %d", gpu, process.pid)
                yield settings
            finally:
                _shutdown(process, env)
