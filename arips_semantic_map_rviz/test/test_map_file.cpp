#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>

#include <yaml-cpp/yaml.h>

#include "arips_semantic_map_rviz/map_file.hpp"

using arips_semantic_map_rviz::writeMapFile;

TEST(MapFile, KeepsPrecisionAndNames)
{
  arips_semantic_map_msgs::msg::SemanticMap map;
  map.header.frame_id = "map";
  map.doors.resize(1);
  map.doors[0].pivot.x = -0.6926114559173584;
  map.locations.resize(1);
  map.locations[0].names = {"office", "b\u00fcro", "a \"b\": c"};
  map.locations[0].yaw_deg = 102.71234567890123;

  const auto path = std::filesystem::temp_directory_path() / "arips_test_map_file.yaml";
  ASSERT_EQ(writeMapFile(map, path.string()), "");
  const YAML::Node yaml = YAML::LoadFile(path.string());
  std::filesystem::remove(path);

  EXPECT_EQ(yaml["header"]["frame_id"].as<std::string>(), "map");
  EXPECT_EQ(yaml["doors"][0]["pivot"]["x"].as<double>(), map.doors[0].pivot.x);
  EXPECT_EQ(yaml["locations"][0]["yaw_deg"].as<double>(), map.locations[0].yaw_deg);
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(yaml["locations"][0]["names"][i].as<std::string>(), map.locations[0].names[i]);
  }
}

TEST(MapFile, ReportsErrors)
{
  EXPECT_NE(writeMapFile(arips_semantic_map_msgs::msg::SemanticMap(), "/nonexistent_folder/map.yaml"), "");
}
