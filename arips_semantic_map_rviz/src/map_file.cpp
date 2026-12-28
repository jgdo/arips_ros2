#include "arips_semantic_map_rviz/map_file.hpp"

#include <limits>
#include <sstream>

#include <QSaveFile>
#include <QString>

namespace arips_semantic_map_rviz
{

std::string writeMapFile(
  const arips_semantic_map_msgs::msg::SemanticMap & map, const std::string & path)
{
  std::ostringstream yaml;
  // The generated writer uses the precision of the stream, by default only 6 digits.
  yaml.precision(std::numeric_limits<double>::max_digits10);
  arips_semantic_map_msgs::msg::to_block_style_yaml(map, yaml);
  const std::string text = yaml.str();

  QSaveFile file(QString::fromStdString(path));
  if (!file.open(QIODevice::WriteOnly) ||
    file.write(text.data(), static_cast<qint64>(text.size())) !=
    static_cast<qint64>(text.size()) || !file.commit())
  {
    return file.errorString().toStdString();
  }
  return "";
}

}  // namespace arips_semantic_map_rviz
