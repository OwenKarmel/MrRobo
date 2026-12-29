"""Host-only watcher for the single agent container in a guarded real trial."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from mrrobo.rigd.client import control_path, local_request


def watch(engine, container, trial):
    # Pin the full ID before monitoring so a later trial cannot be targeted.
    if engine not in ("docker", "podman") or not re.fullmatch(
        "[0-9a-f]{64}", container
    ):
        raise ValueError("expected the assigned agent container")
    while True:
        _, body = local_request(
            control_path(), "GET", "/safety", token=os.environ["RIG_ADMIN_TOKEN"]
        )
        status = json.loads(body)
        if status["task_ended"]:
            if status["termination"] is not None or status.get("operator_ended"):
                # The native model runs on the host, outside the stopped container.
                if directory := os.getenv("RIG_COLLECT_DIR"):
                    try:
                        (Path(directory) / "agent-ended").touch(mode=0o600)
                    except OSError as exc:
                        print(f"Could not notify native client: {exc}", file=sys.stderr)
                assigned = subprocess.check_output(
                    [
                        engine,
                        "ps",
                        "--no-trunc",
                        "-q",
                        "--filter",
                        f"label=mrrobo.trial={trial}",
                    ],
                    text=True,
                    timeout=5,
                ).split()
                if assigned == [container]:
                    subprocess.run(
                        [engine, "stop", "--time", "0", container],
                        timeout=10,
                        check=True,
                    )
            return
        time.sleep(0.1)


if __name__ == "__main__":
    watch(*sys.argv[1:])
