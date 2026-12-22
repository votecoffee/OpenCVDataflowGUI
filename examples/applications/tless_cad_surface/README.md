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

## Check where the camera returned depth

Open one of the **Depth coverage** variants and click **Run once**. The
coverage block checks all 18,238 pixels in the same visible-instance mask
before the scan samples every fourth pixel along both axes. The final ticket
requires at least 95% usable depth, no missing patch larger than 300 pixels,
and a passing CAD check.

| Project | Depth coverage | Largest missing patch | Evaluated distances within 6 mm | Final ticket |
| --- | ---: | ---: | ---: | --- |
| [Original capture](depth_coverage.json) | 99.98% | 4 px | 99.02% | Pass |
| [Local gap](depth_local_gap.json) | 96.69% | 600 px | 98.99% | Fail for the contiguous gap |
| [Large dropout](depth_dropout.json) | 75.04% | 4,549 px | 98.69% | Fail for coverage and contiguous gap |

Open **Locate largest gap on depth** or the filmstrip popout to see the
largest patch outlined. Select **Check depth return coverage** to view the
complete missing mask, the pixel bounding box, and the number of usable
returns. **Measure distance to CAD** uses the surviving points in all
three variants. The dropout controls zero rectangular patches of the original
recorded depth and keep the RGB, mask, camera parameters and pose fixed.

For another application, use a mask or region where you expect the camera
to return depth. Choose your limits for that camera and working distance.
[Tool reference](../../../docs/block-parameters.md#check-depth-return-coverage-3dcheck_depth_coverage)
