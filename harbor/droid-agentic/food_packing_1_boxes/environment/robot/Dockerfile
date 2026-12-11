# The robot server: the mrrobo-worker image (Isaac Lab-Arena + mrrobo) plus this task's scene.
FROM localhost/mrrobo-worker:latest
COPY scene.json /task/environment/scene.json
COPY serve.sh /usr/local/bin/robotd-serve
ENV ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES
ENTRYPOINT []
WORKDIR /task
