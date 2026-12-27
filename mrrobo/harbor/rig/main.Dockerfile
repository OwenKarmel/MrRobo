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
ENV PYTHONPATH=/opt/rebot_control
COPY --from=assets /opt/rebot/urdf/RS /opt/rebot/urdf/RS
WORKDIR /workspace
COPY AGENTS.md .
COPY ready.sh /opt/ready.sh
ENTRYPOINT ["sh", "/opt/ready.sh"]
