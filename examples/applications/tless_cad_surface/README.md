# Compare measured RGB-D surfaces with CAD

Open [project.json](project.json) and click **Run once**. This application
uses a real T-LESS image, depth map and visible-instance mask to measure
object 29 against its original triangle mesh. The mask and pose are
publisher annotations, so the graph starts with the part already identified.

| Project | Input | Expected result |
| --- | --- | --- |
| [Primary capture](project.json) | Frame 220 and its supplied pose | Pass, with a 4.86 mm 95th-percentile surface distance. |
| [Second view](second_view.json) | Frame 230 and its supplied pose | Pass with the same limits and a 3.77 mm 95th-percentile distance. |
| [Pose offset](pose_offset.json) | Frame 220, pose translation changed by 12 mm along camera Z | About 99% of the scan has support, and 5% of evaluated points meet the tolerance. |
| [Low support](low_support.json) | Frame 220, pose translation changed by 30 mm along camera Z | About 30% of the scan has support, below the 80% minimum. |

Follow **Measured depth**, **Sample visible measured surface** and **Scan in
part coordinates**. The depth block uses the publisher's 0.1 mm per code.
The graph backprojects every fourth pixel along both image axes inside the
visible mask, omits missing depth, and inverts the supplied object-to-camera
pose before applying it to the scan. Open the transformed **cloud** in
Flyaround to inspect the recorded surface and color.

In **Measure distance to CAD**, view **Scan-to-mesh deviations** and inspect
the **report**. Green points meet the distance limit, red points exceed it,
and gray points have no usable match within the 18 mm search radius. Amber
marks open reference boundaries if present. The example requires at least
80% supported scan points and at least 95% of evaluated points within 6 mm.
The **defects** and **unsupported** ports expose these selections separately.

The offset controls keep the original RGB, depth and mask unchanged. A
tolerance failure can indicate a pose error, as these controls demonstrate.
The example checks the visible measured surface in the supplied part frame.
Its limits are illustrative and the benchmark does not supply production
tolerances or robot-base calibration. See the [source and data license](SOURCES.md)
and the [robot-base landmark example](../robot_frame_measurement/README.md) for
the separate camera-to-flange-to-base transform chain.
