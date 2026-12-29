FROM python:3.12-slim-bookworm AS main
WORKDIR /workspace
RUN mkdir -m 1777 /policy
CMD ["sleep","infinity"]

FROM main AS inspect
RUN pip install --no-cache-dir inspect-robots==1.0.0 inspect-robots-agent==0.30.0 httpx numpy pillow pyyaml mcap
COPY mrrobo /workspace/mrrobo
RUN python -c "from mrrobo.rebot.physical import PhysicalReBot; from mrrobo.train.inspect_policy import ModelPolicy"
CMD ["python","-m","mrrobo.rebot.physical"]
