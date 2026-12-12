# Check the after-camera view before comparing depth

These offline projects use **SimpleBinPicking · Compare bin captures**. Wire an independent capture's pose to **after_bin_pose** and its rectified calibration to **after_camera**.

| Project | What to inspect |
| --- | --- |
| [Recorded fixed-view final pick](recorded_final_pick.json) · [Before and after](assets/recorded_change.png) | In the last pick of the T-LESS mesh simulation, the declared camera pose agrees and all **622 of 622** target pixels show a lower surface. |
| [Hold on lateral camera movement](hold_on_camera_move.json) · [Camera comparison](assets/lateral_move_comparison.png) | A generated part stays stationary while the camera moves sideways by **90 mm**. Assuming the same view produces a false lower result on **2,535 of 2,535** pixels despite **34,089** shared floor pixels with zero height shift. Checking the after pose reports **unknown** and leaves the lower signal absent. |

Open **overlay** to review the camera result or **graphics** in Flyaround to see the measured 3D returns. For a pose hold, the after cloud is displayed using the declared after transform, with no comparison colors.

The pose check uses the declared camera origins and rotations in the bin frame with allowances of 0.001 mm and 0.0001 degrees for round-off. The comparison assumes a fixed view when the after pose is unwired. A supplied incompatible after calibration raises an input error. The examples require **SimpleBinPicking dev76** and use local files only.

[Data attribution](ATTRIBUTION.md) · [Measurements and source hashes](view-check-study.json) · [Project and asset checksums](view-check-sha256.json)
