# mrrobo-worker: Isaac Lab-Arena + inspect-robots + mrrobo. The same image runs simulator workers on
# the workstation or a cloud RTX machine, and is the base of every Harbor task image.
#
# Build from the Arena image (built with Arena's own docker/build_docker.sh at the pinned commit):
#   docker build -f docker/mrrobo-worker.Dockerfile \
#     --build-arg ARENA_IMAGE=isaaclab_arena:a72262a0f1 -t mrrobo-worker:0.1.0 .
# Record the resulting digest in the run config (workers.worker_image_digest).
ARG ARENA_IMAGE=isaaclab_arena:latest
FROM ${ARENA_IMAGE}

ENV ARENA_ROOT=/workspaces/isaaclab_arena
ENV PATH=/opt/isaaclab-venv/bin:${PATH}

# Harbor needs Python >= 3.12. Isaac Sim 6.2 runs 3.12, so Harbor shares the venv; on an older
# runtime it is installed as a separate uv tool instead.
RUN python - <<'EOF'
import sys
print("python", sys.version)
open("/tmp/py_ok", "w").write("1" if sys.version_info >= (3, 12) else "0")
EOF

COPY pyproject.toml README.md LICENSE /opt/mrrobo/
COPY mrrobo /opt/mrrobo/mrrobo
RUN uv pip install --python /opt/isaaclab-venv/bin/python "/opt/mrrobo" \
 && if [ "$(cat /tmp/py_ok)" = "1" ]; then \
      uv pip install --python /opt/isaaclab-venv/bin/python "harbor==0.27.0"; \
    else \
      uv tool install --python 3.12 "harbor==0.27.0"; \
    fi \
 && python -c 'import openpi_client' \
 && test -f "${ARENA_ROOT}/isaaclab_arena_environments/robolab/tasks/banana_in_bowl.yaml"

WORKDIR /task
