# Dashboard and transport

- The [dashboard](../../arips_web_dashboard/web/index.html) serves camera feeds
  through `web_video_server` with `type=ros_compressed`. Pass the base topic
  with literal slashes (e.g. `/wrist_cam/image_raw`), not a percent-encoded
  name or a topic ending in `/compressed`. The server appends `/compressed`;
  if it is not advertised when the request starts, the server can fall back
  to subscribing to and encoding the raw stream. To verify passthrough,
  compare a served JPEG to its ROS compressed payload and check that the
  dashboard adds no raw subscriber.
- For large local point clouds on Zenoh, a shared-memory pool being present
  is not proof that payloads use it. Check that the publisher and subscriber
  map the same data pool and compare loopback traffic with received payload
  bytes. Over a slower link, estimate frame transfer time from payload size
  and measured throughput before tuning fragment drop timeouts.
