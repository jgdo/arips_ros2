# Object grasping

- [Object grasping](../../object_grasping/README.md) runs SAM3-LiteText detection
  and CCMP cross-view matching as separate services; the UI owns depth
  projection and robot execution. See
  [the service tests](../../object_grasping/test/test_services.py) for the
  interface. [SAM3 inference](../../object_grasping/object_grasping/segmentation.py)
  uses bfloat16 for CUDA image inputs and weights; CPU uses float32.
  [CCMP](../../object_grasping/object_grasping/correspondence.py) defaults to
  inference without test-time training, which can add substantial latency
  and memory use. Review the package setup script before running it to fetch
  a single weight file; full setup also changes Python dependencies.
- [Shape grasping](../../object_grasping/object_grasping/shape_grasp.py) projects
  mask-filtered points to the `tool0` XY plane. The highest point wins when
  projections share a pixel (smallest Z because `tool0` +Z points down).
  Candidate scoring can compare reachable joint branches to the current
  arm position; do not score the prismatic slider in revolute degrees.
  Run the package's isolated tests before relying on changes to projection,
  grasp ranking, or stop behavior.
