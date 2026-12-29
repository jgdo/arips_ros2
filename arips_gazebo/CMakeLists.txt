cmake_minimum_required(VERSION 3.20)
project(arips_gazebo)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch config media urdf worlds
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/reset_door_test.py scripts/check_docking.py
  scripts/sample_grasp_poses.py scripts/show_markers.py scripts/open_door.py
  scripts/reset_fetch_test.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_sample_grasp_poses test/test_sample_grasp_poses.py)
endif()

ament_package()
