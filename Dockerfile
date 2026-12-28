ARG ROS_DISTRO=lyrical

FROM ros:${ROS_DISTRO} AS base

ARG ROS_DISTRO
ARG USERNAME=rosuser
ARG USER_UID=1000
ARG USER_GID=$USER_UID

# Remove existing user/group with UID/GID 1000 if present
RUN if getent passwd 1000 > /dev/null 2>&1; then userdel -r $(getent passwd 1000 | cut -d: -f1); fi \
    && if getent group 1000 > /dev/null 2>&1; then groupdel $(getent group 1000 | cut -d: -f1); fi

# Create a non-root user
RUN groupadd --gid $USER_GID $USERNAME \
    && useradd -s /bin/bash --uid $USER_UID --gid $USER_GID -m $USERNAME \
    && apt-get update \
    && apt-get install -y sudo \
    && echo "$USERNAME ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME

RUN sudo usermod -a -G dialout $USERNAME

# Install additional packages
RUN apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
        git \
        bash-completion \
        python3-pip \
        pipx \
        python3-serial \
        git \
        ssh \
        psmisc \
        rsync \
        nano \
        ripgrep \
        mesa-utils \
        ros-${ROS_DISTRO}-rosbridge-suite \
        ros-${ROS_DISTRO}-moveit \
        ros-${ROS_DISTRO}-joint-state-publisher \
        ros-${ROS_DISTRO}-joint-state-publisher-gui \
        ros-${ROS_DISTRO}-robot-localization \
        ros-${ROS_DISTRO}-navigation2 \
        ros-${ROS_DISTRO}-nav2-bringup \
        ros-${ROS_DISTRO}-rqt-tf-tree \
        ros-${ROS_DISTRO}-controller-manager \
        ros-${ROS_DISTRO}-forward-command-controller \
        ros-${ROS_DISTRO}-ros2controlcli \
        ros-${ROS_DISTRO}-joint-trajectory-controller \
        ros-${ROS_DISTRO}-nav2-loopback-sim \
        ros-${ROS_DISTRO}-image-transport-plugins \
        ros-${ROS_DISTRO}-pick-ik \
        ros-${ROS_DISTRO}-moveit-servo \
        ros-${ROS_DISTRO}-moveit-py \
        ros-${ROS_DISTRO}-rosbag2-storage-mcap \
        ros-${ROS_DISTRO}-teleop-twist-joy \
        ros-${ROS_DISTRO}-pcl-ros \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && sudo apt install -y $(apt-cache search --names-only "^ros-${ROS_DISTRO}-.*-image-transport$" | awk '{print $1}') && rm -rf /var/lib/apt/lists/*

ENV SETUP_BASH=/opt/ros/${ROS_DISTRO}/setup.bash
RUN echo "source $SETUP_BASH" >> /home/$USERNAME/.bashrc
RUN echo "export PATH=\$PATH:/home/$USERNAME/.local/bin" >> /home/$USERNAME/.bashrc
RUN echo "if [ -f /home/$USERNAME/colcon_ws/install/setup.bash ]; then source /home/$USERNAME/colcon_ws/install/setup.bash; fi" >> /home/$USERNAME/.bashrc

ENV PYTHONPYCACHEPREFIX=/home/$USERNAME/.cache/pycache


# ── dev stage ──────────────────────────────────────────────
FROM base AS dev

ARG ROS_DISTRO
ARG USERNAME=rosuser

RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-${ROS_DISTRO}-rviz2 \
        ros-${ROS_DISTRO}-rqt \
        ros-${ROS_DISTRO}-rqt-common-plugins \
        ros-${ROS_DISTRO}-rqt-robot-steering \
        ros-${ROS_DISTRO}-tf-transformations \
        ros-${ROS_DISTRO}-joint-state-publisher-gui \
        x11-apps \
    && rm -rf /var/lib/apt/lists/*

USER $USERNAME
# setup ROS2 workspace
#RUN mkdir -p /home/$USERNAME/colcon_ws/src
#COPY --chown=$USERNAME:$USERNAME .colcon_defaults.yaml /home/$USERNAME/colcon_ws/colcon_defaults.yaml

WORKDIR /home/$USERNAME/colcon_ws

# ── robot stage ────────────────────────────────────────────
FROM base AS robot

ARG USERNAME=rosuser

USER $USERNAME

# build ydlidar-sdk
RUN git clone https://github.com/YDLIDAR/YDLidar-SDK.git /home/$USERNAME/YDLidar-SDK
RUN cd /home/$USERNAME/YDLidar-SDK && mkdir build && cd build && cmake .. && make -j && sudo make install

WORKDIR /home/$USERNAME/colcon_ws
