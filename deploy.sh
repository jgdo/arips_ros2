#!/bin/bash

# Deploy the upstream STVL source before the Nav2 config that uses it.
rsync --numeric-ids -az --delete /home/rosuser/colcon_ws/src/spatio_temporal_voxel_layer/ jgdo@arips:/home/jgdo/colcon_ws/src/spatio_temporal_voxel_layer || exit $?
rsync --numeric-ids -az --delete /home/rosuser/colcon_ws/src/arips_ros2/ jgdo@arips:/home/jgdo/colcon_ws/src/arips_ros2
rsync --numeric-ids -az --delete /home/rosuser/colcon_ws/src/arips_models/ jgdo@arips:/home/jgdo/colcon_ws/src/arips_models
rsync --numeric-ids -az --delete /home/rosuser/colcon_ws/src/nav2_smac_planner/ jgdo@arips:/home/jgdo/colcon_ws/src/nav2_smac_planner
rsync --numeric-ids -az --delete /home/rosuser/colcon_ws/src/sts_hardware_interface/ jgdo@arips:/home/jgdo/colcon_ws/src/sts_hardware_interface

#rsync --numeric-ids -az --delete /home/rosuser/colcon_ws/src/lerobot-rosetta/ jgdo@arips:/home/jgdo/colcon_ws/src/lerobot-rosetta
#rsync --numeric-ids -az --delete /home/rosuser/colcon_ws/src/rosetta/ jgdo@arips:/home/jgdo/colcon_ws/src/rosetta
#rsync --numeric-ids -az --delete /home/rosuser/colcon_ws/src/rosetta_recorder_cpp/ jgdo@arips:/home/jgdo/colcon_ws/src/rosetta_recorder_cpp
#rsync --numeric-ids -az --delete /home/rosuser/colcon_ws/src/lerobot-robot-rosetta/ jgdo@arips:/home/jgdo/colcon_ws/src/lerobot-robot-rosetta
#rsync --numeric-ids -az --delete /home/rosuser/colcon_ws/src/rosetta_interfaces/ jgdo@arips:/home/jgdo/colcon_ws/src/rosetta_interfaces