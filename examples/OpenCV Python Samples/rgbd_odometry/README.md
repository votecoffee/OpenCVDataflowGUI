# Compare three RGB-D odometry modes

Open [rgbd_odometry.json](rgbd_odometry.json) and click **Run**. Inspect
**Pose** on the three odometry blocks. Each reports the rigid transform that
maps points from the reference camera to the moved camera. The
**Translation** and **Rotation** outputs give the magnitudes of that
transform.

| Mode | Evidence used | Translation error | Rotation error |
| --- | --- | ---: | ---: |
| Depth | Surface geometry | 0.04 mm | 0.0014° |
| Color-assisted | Image intensities with registered depth | 2.30 mm | 0.107° |
| Combined RGB-D | Surface geometry and image intensities | 0.07 mm | 0.0015° |

These are measured errors on the bundled synthetic pair, relative to the
[known pose](assets/scene_truth.json). The camera center moved approximately
31.6 mm and the camera rotated about 0.79°. The sign of the reported
translation describes the coordinate transform between the views.

**Reproject reference onto moved grid** applies the combined estimate.
Compare its preview with **Moved camera depth**. Across pixels that received
a projected sample, the depth RMSE drops from 20.9 mm to 0.94 mm. About 96%
of the moved view is covered. **View registered surface in 3D** shows the
reprojected points in the moved camera frame, colored from the moved view.

The inputs are two original 240 × 180 pairs of registered color and depth PNGs,
covered by this repository's MIT license. The depth PNGs store millimetres
and the readers convert them to metres. The scene uses a textured curved
surface so all three modes have a signal to track. A comparison using the
reference inputs on both sides returns an identity pose. If replacing the
fixtures, use nearby views of a rigid scene with color and depth aligned
within each view and set the matching undistorted pinhole intrinsics.

Adapted from [OpenCV's odometry sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/odometry.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
