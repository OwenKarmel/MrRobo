# The robot server on the CPU stand-in robot (mrrobo.robotd.backends.fake): robotd's own code only.
FROM python:3.12-slim-bookworm
RUN pip install --no-cache-dir numpy
COPY src /opt/robotd
ENV PYTHONPATH=/opt/robotd
