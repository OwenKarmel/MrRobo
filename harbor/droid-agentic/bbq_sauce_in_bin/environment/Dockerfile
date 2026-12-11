# The agent's container: the robot client only (no simulator, no scene, no solution). The base image
# has git, curl, python3, node and npm, which agent installers (Claude Code, Codex, Gemini CLI) use;
# ripgrep and uv (Kimi CLI) come as static downloads, so building needs no apt.
FROM node:22-bookworm
RUN set -e; \
    curl -fsSL https://github.com/BurntSushi/ripgrep/releases/download/14.1.1/ripgrep-14.1.1-x86_64-unknown-linux-musl.tar.gz \
      | tar -xz -C /tmp && mv /tmp/ripgrep-14.1.1-x86_64-unknown-linux-musl/rg /usr/local/bin/rg && rm -rf /tmp/ripgrep-*; \
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh; \
    uv pip install --system --break-system-packages --no-cache numpy
COPY robot_client.py robot_mcp.py /opt/robot/
RUN printf '#!/bin/sh\nexec python3 /opt/robot/robot_client.py "$@"\n' > /usr/local/bin/robot \
 && printf '#!/bin/sh\nexec python3 /opt/robot/robot_mcp.py "$@"\n' > /usr/local/bin/robot-mcp \
 && chmod +x /usr/local/bin/robot /usr/local/bin/robot-mcp
ENV PYTHONPATH=/opt/robot MRROBO_ROBOT_URL=http://robot:7311 MRROBO_LOOK_DIR=/workspace/looks
WORKDIR /workspace
