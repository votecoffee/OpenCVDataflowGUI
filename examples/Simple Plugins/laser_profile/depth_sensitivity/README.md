# Laser depth sensitivity

Open a project and run once. Select **Review depth sensitivity**. In
**Cloud / cloud**, green original points meet the configured axial limit,
pink points exceed it, and amber points have a probe outside the working
range. **Output / chart** shows camera-Z change by original source bin.

| Project | Expected result for a ±0.25 px probe |
| --- | --- |
| [Comfortable incidence](comfortable.json) | 360 original points assessed at about 0.13 mm maximum depth change. |
| [Shallow incidence](shallow.json) | 360 points exceed the 0.5 mm limit, with about 2.62 mm maximum change. |
| [Depth boundary](depth_boundary.json) | All 360 original points remain in the cloud. One probe at each point leaves the taught axial range. |

Use the **report** output of a calibrated SimpleLaserProfile as the input to
this review. The generated profiles hold calibration fixed and show the
depth effect of the selected displacement. The examples use the
[MIT license](LICENSE).
