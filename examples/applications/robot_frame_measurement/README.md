# Measure depth landmarks in the robot base frame

Open [project.json](project.json) and choose
**Run All**. The graph reads three synthetic uint16 depth captures, samples
three taught pixels, and uses two rigid transforms to express the camera
measurements in the robot base frame. The flange is held at one recorded pose
throughout this replay. The camera mount and nominal points are supplied.

| Capture | Expected result |
| --- | --- |
| `nominal.png` | Pass. All three landmarks are within 2 mm of their nominal base positions. |
| `displaced.png` | Fail. Landmark 2 is 8 mm deeper along the camera axis and about 8.13 mm from its nominal base position. |
| `missing.png` | Fail. Landmark 3 has no depth return. Only two points are measured. |

Select **Measure landmarks in robot base**. Open `base_cloud` in Flyaround
to see measured XYZ, `sample_report` to see each requested pixel and whether
depth was available, and `pairs` for differences in meters. The nominal base
points are **[480, −470, 710]**, **[470, −470, 910]**, and **[330, −470, 810]**
in millimeters. **Robot-base landmark controls** validates the three ticket
verdicts and checks the failure reasons.

## Reuse the ToolBlock

Import the [ToolBlock](toolblocks/robot_frame_measurement.toolblock.json) and
connect undistorted axial depth, matching camera intrinsics, the taught
camera-to-flange transform, the flange-to-base pose recorded for that depth
capture, and nominal XYZ in the robot base. The graph composes
`base_from_flange @ flange_from_camera`. Pose translations and measured points
use millimeters in the example. The comparison accepts nominal clouds in
meters or millimeters and expresses tolerances in meters.

Edit the landmark pixels, distance tolerance and correspondence radius in the
ToolBlock. Use a radius larger than the tolerance and less than half the
minimum nominal landmark spacing to keep neighboring matches distinct. For
moving observations, feed the flange pose synchronized with each depth capture.
See [hand–eye calibration](<../../opencv tools/hand_eye_calibration/README.md>)
for fitting the camera mount from paired poses.
The [moving capture replay](../moving_robot_frame/README.md) uses timestamped flange feedback.
The [T-LESS scan-to-CAD replay](../tless_cad_surface/README.md) uses measured
depth and publisher poses to check a visible surface in part coordinates.

This is an offline geometry and ticket-validation fixture. Its generated
images and analytic poses establish the expected coordinates. Physical camera,
robot and synchronization accuracy remain unmeasured. The original synthetic
assets are covered by the project [MIT license](../../../LICENSE).
`build_example.py` regenerates the images, project and ToolBlock.
