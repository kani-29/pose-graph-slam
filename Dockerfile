
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# ==================================================
# Base dependencies
# ==================================================
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    git \
    gnupg \
    lsb-release \
    build-essential \
    cmake \
    pkg-config \
    python3-pip \
    python3-numpy \
    python3-scipy \
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-vcstool \
    locales \
    software-properties-common \
    libeigen3-dev \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8

# ==================================================
# ROS 2 Jazzy repository
# ==================================================
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg && \
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
    http://packages.ros.org/ros2/ubuntu noble main" \
    > /etc/apt/sources.list.d/ros2.list

# ==================================================
# ROS 2 Jazzy Desktop
# ==================================================
RUN apt-get update && apt-get install -y \
    ros-jazzy-desktop \
    ros-dev-tools \
    && rm -rf /var/lib/apt/lists/*

# ==================================================
# rosdep initialization
# ==================================================
RUN rosdep init && rosdep update

# ==================================================
# Gazebo Harmonic integration
# ==================================================
RUN apt-get update && apt-get install -y \
    ros-jazzy-ros-gz \
    ros-jazzy-ros-gz-sim \
    ros-jazzy-ros-gz-bridge \
    && rm -rf /var/lib/apt/lists/*

# ==================================================
# Navigation and robotics packages
# ==================================================
RUN apt-get update && apt-get install -y \
    ros-jazzy-rviz2 \
    ros-jazzy-navigation2 \
    ros-jazzy-nav2-bringup \
    ros-jazzy-robot-state-publisher \
    ros-jazzy-tf2-ros \
    ros-jazzy-xacro \
    ros-jazzy-joint-state-publisher \
    ros-jazzy-joint-state-publisher-gui \
    && rm -rf /var/lib/apt/lists/*

# ==================================================
# ROS 2 workspace
# ==================================================
WORKDIR /root/ros2_ws/src

# TurtleBot3 repositories
RUN git clone https://github.com/ROBOTIS-GIT/turtlebot3.git && \
    git clone https://github.com/ROBOTIS-GIT/turtlebot3_msgs.git && \
    git clone https://github.com/ROBOTIS-GIT/turtlebot3_simulations.git

# ==================================================
# Your Pose Graph SLAM repository
# ==================================================
RUN git clone --depth 1 --branch main \
    https://github.com/kani-29/pose-graph-slam.git \
    pose_graph_slam_repo

# ==================================================
# Build workspace
# ==================================================
WORKDIR /root/ros2_ws

RUN source /opt/ros/jazzy/setup.bash && \
    rosdep install \
      --from-paths src \
      --ignore-src \
      --rosdistro jazzy \
      -r -y && \
    colcon build --symlink-install

# ==================================================
# ROS environment
# ==================================================
ENV ROS_DISTRO=jazzy
ENV TURTLEBOT3_MODEL=burger

RUN echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc && \
    echo "source /root/ros2_ws/install/setup.bash" >> /root/.bashrc

# ==================================================
# Gazebo environment
# ==================================================
ENV GZ_SIM_RESOURCE_PATH=/root/ros2_ws/install/share

# ==================================================
# GUI environment
# ==================================================
ENV QT_X11_NO_MITSHM=1
ENV LIBGL_ALWAYS_SOFTWARE=0
ENV NO_AT_BRIDGE=1

# ==================================================
# Default working directory
# ==================================================
WORKDIR /root/ros2_ws

CMD ["bash"]
