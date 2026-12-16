# Motion stereo

- [Motion stereo](../../xyz_stereo/README.md) uses camera poses at image
  acquisition time and rectified intrinsics from `CameraInfo.P` for
  `image_rect`. The TF baseline length determines metric scale. Rotation
  that primarily shifts disparity along epipolar lines is weakly observed;
  [pose refinement](../../xyz_stereo/xyz_stereo/stereo.py) keeps it close to TF
  so depth does not drift across repeated pairs. The cloud is expressed in
  the second optical frame and uses the second acquisition stamp.
- Use only one provider for `/trigger_first` and `/trigger_second`: stop
  `stereo_cloud` before using the [passive recorder](../../xyz_stereo/record_pairs.py).
  The recorder rejects stale frames and requires the second stamp to be
  newer than the first. `std_srvs/srv/Empty` cannot report capture success;
  check the recorder or stereo node logs, including when using the dashboard.
