# Task image: the shared mrrobo-worker image (Isaac Lab-Arena + inspect-robots + mrrobo)
# plus this task's scene definition.
FROM $image
COPY scene.json /task/environment/scene.json
ENV MRROBO_TASK_DIR=/task
WORKDIR /task
