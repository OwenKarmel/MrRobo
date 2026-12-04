# Task image: the shared mrrobo-worker image (Isaac Lab-Arena + inspect-robots + mrrobo)
# plus this task's scene definition.
FROM localhost/mrrobo-worker:latest
COPY scene.json /task/environment/scene.json
ENV MRROBO_TASK_DIR=/task ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES
# Arena's entrypoint re-runs the command as a freshly created user; Harbor execs as root.
ENTRYPOINT []
WORKDIR /task
