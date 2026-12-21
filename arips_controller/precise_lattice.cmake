find_package(nav2_smac_planner REQUIRED)
add_library(precise_lattice SHARED src/precise_lattice.cpp)
target_link_libraries(precise_lattice PRIVATE
  nav2_smac_planner::nav2_smac_planner_lattice pluginlib::pluginlib)
pluginlib_export_plugin_description_file(nav2_core precise_lattice.xml)
install(TARGETS precise_lattice LIBRARY DESTINATION lib)
