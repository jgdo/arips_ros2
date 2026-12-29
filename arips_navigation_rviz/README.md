# arips_navigation_rviz

A small replacement for the Nav2 panel and the **Nav2 Goal** tool in RViz.

- **Navigation** panel (`arips_navigation_rviz/NavigationPanel`): shows **Idle** or **Running** and
  has a **Cancel** button. Goals of other clients count as running and are canceled too.
- **Navigate to pose** tool (`arips_navigation_rviz/NavigateToPoseTool`, shortcut `v`): draw a pose
  on the map to drive there. The tool cancels all `/navigate_to_pose` goals first and sends the new
  one when they have ended. It also works without the panel.

- **Dock at pose** tool (`arips_navigation_rviz/DockAtPoseTool`, shortcut `b`): the same, but the robot
  docks at the table or other edge at the pose. It needs the door navigation of `nav2.launch.py`, not Stage.

If the old goal does not end within 10 s, the new goal is dropped and the panel shows an error.
Cancel also drops a goal that is still waiting for the old one to end.

The [ARIPS](../arips_launch/config) and [Stage](../arips_stage/config/stage.rviz) RViz configurations
include both.

Run the tests from the workspace directory:

```bash
colcon test --packages-select arips_navigation_rviz
colcon test-result --test-result-base build/arips_navigation_rviz --verbose
```
