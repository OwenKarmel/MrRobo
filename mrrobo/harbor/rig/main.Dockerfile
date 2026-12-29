FROM python:3.12-bookworm
COPY --from=assets /usr/local/bin/node /usr/local/bin/node
COPY --from=assets /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
 && apt-get update && apt-get install -y --no-install-recommends can-utils iproute2 v4l-utils ffmpeg ripgrep && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir python-can motorbridge==0.6.1 opencv-python-headless pyyaml \
    "robstride-dynamics @ git+https://github.com/RobStride/Python_Sample@cbf977e56c842d57a65f3f17c1b1ecaef002c424" \
    "lerobot[rebot] @ git+https://github.com/huggingface/lerobot@822ae5f0ec819d363db869d706ef4aa5a307a252"
RUN git clone https://github.com/LAN-GER/rebot_control /opt/rebot_control && git -C /opt/rebot_control checkout a901ec109ad99d7140c9b2110c618f54a9107ae9
# Terminus starts offline. Keep the large robotics layers independently cached.
RUN apt-get update && apt-get install -y --no-install-recommends tmux asciinema \
 && tmux -V && asciinema --version && rm -rf /var/lib/apt/lists/*
# The pinned Seeed SDK supports Python 3.10–3.11. Keep LeRobot on 3.12.
# Export the full tracked tree including examples, configs, meshes and tests.
RUN --mount=from=assets,source=/opt/rebot,target=/tmp/seeed \
    mkdir /opt/rebot && git -C /tmp/seeed archive HEAD -o /tmp/seeed.tar \
 && tar -xf /tmp/seeed.tar -C /opt/rebot && rm /tmp/seeed.tar
RUN apt-get update && apt-get install -y --no-install-recommends python3.11-venv python3-tk \
 && rm -rf /var/lib/apt/lists/* && /usr/bin/python3.11 -m venv /opt/seeed
ENV PYTHONPATH=/opt/rebot_control:/opt/rebot
RUN python -c 'import tomllib; p=tomllib.load(open("/opt/rebot/pyproject.toml","rb"))["project"]; print(*p["dependencies"], *p["optional-dependencies"]["identification"], sep="\n")' > /tmp/seeed.txt \
 && /opt/seeed/bin/python -m pip install --no-cache-dir -r /tmp/seeed.txt python-can \
 && python -m pip install --no-cache-dir -r /tmp/seeed.txt && rm /tmp/seeed.txt \
 && for py in python /opt/seeed/bin/python; do \
      "$py" -c 'from reBotArm_control_py.actuator.rebotarm import RebotArm; import pinocchio, meshcat; RebotArm("rebotarm_rs.yaml")' || exit 1; \
    done
WORKDIR /workspace
COPY ready.sh /opt/ready.sh
ENTRYPOINT ["sh", "/opt/ready.sh"]
