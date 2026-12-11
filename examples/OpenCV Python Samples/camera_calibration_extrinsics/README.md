# View fitted camera and board poses

Open [the project](camera_calibration_extrinsics.json) and click **Run once**.
The project fits a camera from the ten rendered checkerboard views in the
[pinhole calibration sample](../pinhole_camera_calibration/README.md).
The two scenes use the same fitted intrinsics and board-to-camera poses.

- **Fixed board, moving camera frusta** shows where each camera center
  and viewing direction fall in the board's coordinate frame.
- **Fixed camera, moving board outlines** shows the ten board poses in
  the camera's coordinate frame. The outline spans the inner corners and uses
  the corner order from the fit.
- Open **Cloud** in Flyaround to orbit a scene, or open the adjacent
  **Preview** output for a fixed view. The pale outline is fixed.
  **Report** associates each colored outline with the input filename,
  fitted reprojection RMS, and transform into the displayed frame.

Set **View number** to 1–10 to inspect one capture. Set it to zero to
show the full set. **Board width**, **Board height**, and **Frustum
depth** use the fit's units, millimeters in this project. The camera
frustum uses the ideal pinhole rays. Changing its display depth scales
the frustum without changing its fitted position or orientation.

Adapted from [OpenCV's extrinsics visualization sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/camera_calibration_show_extrinsics.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The graph uses the calibration block's fit report in place of a YAML
file. It uses Flyaround and point-cloud previews to display the outlines.
The reused synthetic checkerboard fixtures are distributed under the
repository's MIT license.
