FROM ros:lyrical-ros-base AS base

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /ros2_ws

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    libgl1 \
    libglib2.0-0 \
    libegl1 \
    libgles2 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

FROM base AS builder

SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*

COPY src/ ./src/
RUN source "/opt/ros/${ROS_DISTRO}/setup.bash" \
    && colcon build --packages-select ballistics

FROM builder AS dev

COPY requirements-dev.txt ./
RUN pip install --no-cache-dir --break-system-packages -r requirements-dev.txt

COPY dame.mp4 model.pkl pose_landmarker_lite.task ./
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["pytest", "-v", "src/ballistics/test"]

FROM base AS runtime

COPY --from=builder /ros2_ws/install ./install
COPY dame.mp4 model.pkl pose_landmarker_lite.task ./
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["ros2", "launch", "ballistics", "ballistics.launch.py"]
