# syntax=docker/dockerfile:1.19
FROM ros:jazzy-ros-base

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglfw3 libgles2 \
    python3-colcon-common-extensions python3-numpy python3-opencv python3-pil \
    python3-pip python3-pytest python3-vcstool python3-yaml \
    ros-jazzy-control-msgs ros-jazzy-joint-state-broadcaster ros-jazzy-joint-trajectory-controller \
    ros-jazzy-mecanum-drive-controller ros-jazzy-message-filters ros-jazzy-robot-state-publisher \
    ros-jazzy-ros2-control ros-jazzy-tf2-ros \
    ros-jazzy-vision-msgs ros-jazzy-xacro \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-client.txt /tmp/requirements-client.txt
RUN python3 -m pip install --no-cache-dir --break-system-packages \
    -r /tmp/requirements-client.txt 'mujoco==4.0.1' 'pycollada==0.9.2' 'scipy==1.15.3'

COPY docker/dependencies.repos /tmp/dependencies.repos
RUN mkdir -p /workspace && vcs import /workspace < /tmp/dependencies.repos

COPY --from=itmo_pr --exclude=.git --exclude=.venv / /workspace/ITMO_PR/

ARG ITMO_PR_ROS_PATH=ros
WORKDIR /opt/vla_ros
RUN source /opt/ros/jazzy/setup.bash && \
    test -d "/workspace/ITMO_PR/${ITMO_PR_ROS_PATH}" && \
    colcon build --merge-install \
      --base-paths "/workspace/ITMO_PR/${ITMO_PR_ROS_PATH}" /workspace/platform \
      --cmake-args -DBUILD_TESTING=OFF

ENV MUJOCO_GL=egl \
    EGL_PLATFORM=surfaceless \
    LIBGL_ALWAYS_SOFTWARE=1 \
    PYTHONPATH=/workspace/ITMO_PR \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace/VLA
COPY . .
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/vla-entrypoint
ENTRYPOINT ["/usr/local/bin/vla-entrypoint"]
CMD ["bash"]
