FROM ros:jazzy-ros-base

SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-colcon-common-extensions \
    python3-numpy \
    python3-pytest \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/ros2_ws
COPY ros2_ws/src ./src

RUN source /opt/ros/jazzy/setup.bash && \
    colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release

ENTRYPOINT ["/bin/bash", "-c", "source /opt/ros/jazzy/setup.bash && source /workspace/ros2_ws/install/setup.bash && exec \"$@\"", "--"]
CMD ["ros2", "launch", "navlab_py", "navlab_sim.launch.py"]
