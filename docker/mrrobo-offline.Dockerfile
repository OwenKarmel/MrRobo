# The build context is a dedicated, trusted Isaac 6.2 asset root. It must
# contain Isaac/IsaacLab/Arena and the referenced Props and Materials.
ARG WORKER_IMAGE=mrrobo-worker:0.1.0
FROM ${WORKER_IMAGE}
COPY Isaac /opt/isaac-assets/Isaac
ENV ISAACSIM_ASSET_ROOT=/opt/isaac-assets
