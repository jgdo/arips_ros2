#ifndef ARIPS_SEMANTIC_MAP_RVIZ__MAP_FILE_HPP_
#define ARIPS_SEMANTIC_MAP_RVIZ__MAP_FILE_HPP_

#include <string>

#include <arips_semantic_map_msgs/msg/semantic_map.hpp>

namespace arips_semantic_map_rviz
{

/// Write the map in the YAML format of semantic_map_server. Replaces the file only when
/// everything is written. Returns an error message, empty on success.
std::string writeMapFile(
  const arips_semantic_map_msgs::msg::SemanticMap & map, const std::string & path);

}  // namespace arips_semantic_map_rviz

#endif  // ARIPS_SEMANTIC_MAP_RVIZ__MAP_FILE_HPP_
