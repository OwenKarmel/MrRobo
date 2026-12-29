"""Private Harbor collector for host-operated Rigd hardware trials."""

import shutil
from pathlib import Path

from .isolation import offline


def hardware_collector(root: Path) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).parents[1] / "rigd/client.py", root / "collect.py")
    (root / "Dockerfile").write_text(
        'FROM python:3.12-slim-bookworm\nCOPY collect.py /srv/collect.py\nARG COLLECT_UID\nARG COLLECT_GID\n'
        'RUN install -d -m 0700 -o "$COLLECT_UID" -g "$COLLECT_GID" /rig-export\n'
        'USER ${COLLECT_UID}:${COLLECT_GID}\nCMD ["sleep", "infinity"]\n'
    )
    return {
        "build": {
            "context": "${CONTEXT_DIR}/rig",
            "args": {
                "COLLECT_UID": "${MRROBO_WORKER_UID:?}",
                "COLLECT_GID": "${MRROBO_WORKER_GID:?}",
            },
        },
        **offline(),
        "volumes": ["${RIG_COLLECT_DIR:?}:/run/rigd:ro"],
    }
