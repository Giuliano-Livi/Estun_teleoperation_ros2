# ROS 2 Humble workspace for the ESTUN ER4-550-MI (estun_ros2, estun_description,
# estun_mini, joint_position_ramp). Sources are bind-mounted at /ws/src, not copied.
FROM osrf/ros:humble-desktop

ARG USER_UID=1000
ARG USER_GID=1000
ARG USERNAME=ros

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git git-lfs sudo iproute2 iputils-ping net-tools \
        python3-colcon-common-extensions python3-rosdep python3-vcstool \
        python3-pip python3-venv \
        libyaml-cpp-dev libgtest-dev \
        ros-humble-ros2-control \
        ros-humble-ros2-controllers \
        ros-humble-controller-manager \
        ros-humble-realtime-tools \
        ros-humble-moveit \
        ros-humble-moveit-servo \
        ros-humble-moveit-ros-control-interface \
        ros-humble-moveit-setup-assistant \
        ros-humble-pilz-industrial-motion-planner \
        ros-humble-joint-state-publisher-gui \
        ros-humble-xacro \
        ros-humble-yaml-cpp-vendor \
        ros-humble-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

# MediaPipe needs numpy 2 / OpenCV 5, which break the system ROS packages (matplotlib, cv_bridge).
# It lives in its own virtualenv; the ROS Python modules are reached through PYTHONPATH.
RUN python3 -m venv /opt/handvenv \
    && /opt/handvenv/bin/pip install --no-cache-dir mediapipe==1.2.2 pyyaml

# Non-root user matching the host UID so files in the mounted sources stay yours.
# Ubuntu 22.04 images may already hold UID 1000 (ubuntu); remove it first.
RUN (getent passwd ${USER_UID} | cut -d: -f1 | xargs -r userdel -r || true) \
    && (getent group ${USER_GID} >/dev/null || groupadd -g ${USER_GID} ${USERNAME}) \
    && useradd -m -u ${USER_UID} -g ${USER_GID} -s /bin/bash ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && mkdir -p /ws/src /ws/_out /home/${USERNAME}/.ros && chown -R ${USER_UID}:${USER_GID} /ws /home/${USERNAME}/.ros

COPY docker/entrypoint.sh /entrypoint.sh
COPY docker/ws-build /usr/local/bin/ws-build
RUN chmod +x /entrypoint.sh /usr/local/bin/ws-build

USER ${USERNAME}
WORKDIR /ws
ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
