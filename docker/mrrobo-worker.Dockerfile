# mrrobo-worker: Isaac Lab-Arena + inspect-robots + mrrobo. The same image runs simulator workers on
# the workstation or a cloud RTX machine, and is the base of the Harbor simulator images.
#
# Build from the Arena image (built with Arena's own docker/build_docker.sh at the pinned commit):
#   docker build -f docker/mrrobo-worker.Dockerfile \
#     --build-arg ARENA_IMAGE=isaaclab_arena:a72262a0f1 -t mrrobo-worker:0.1.0 .
# Add --build-arg TORCH_CUDA=cu128 on hosts whose NVIDIA driver is older than 580 (see below).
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

# Arena installs torch from the CUDA 13 index, which needs NVIDIA driver >= 580. On an older driver,
# pass e.g. --build-arg TORCH_CUDA=cu128 to reinstall the same torch/torchvision release (and CUDA 12
# cuda-bindings/cuda-toolkit) from that CUDA index, matching a host Arena venv installed that way.
ARG TORCH_CUDA=""
RUN if [ -n "${TORCH_CUDA}" ]; then \
      set -e; \
      torch=$(python -c 'import torch; print(torch.__version__.split("+")[0])'); \
      vision=$(python -c 'import torchvision; print(torchvision.__version__.split("+")[0])'); \
      cuda=""; case "${TORCH_CUDA}" in cu12*) cuda='cuda-bindings<13 cuda-toolkit<13';; esac; \
      uv pip install --python /opt/isaaclab-venv/bin/python \
        --extra-index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" --index-strategy unsafe-best-match \
        "torch==${torch}+${TORCH_CUDA}" "torchvision==${vision}+${TORCH_CUDA}" ${cuda}; \
    fi

COPY pyproject.toml README.md LICENSE /opt/mrrobo/
COPY mrrobo /opt/mrrobo/mrrobo
RUN uv pip install --python /opt/isaaclab-venv/bin/python "/opt/mrrobo" \
 && if [ "$(cat /tmp/py_ok)" = "1" ]; then \
      uv pip install --python /opt/isaaclab-venv/bin/python "harbor==0.30.0"; \
    else \
      uv tool install --python 3.12 "harbor==0.30.0"; \
    fi \
 && python -c 'import openpi_client' \
 && test -f "${ARENA_ROOT}/isaaclab_arena_environments/robolab/tasks/banana_in_bowl.yaml"

WORKDIR /task
