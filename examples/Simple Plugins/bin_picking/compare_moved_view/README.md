# Compare a bin from a moved camera

These four generated first-return controls use **SimpleBinPicking · Compare bin captures** with **View mode** set to **Project before points**. The camera moves sideways by **210 mm**. The block checks the prior target against four measured pixels in the after view and reports evidence on the before grid.

| Project | Expected result |
| --- | --- |
| [Part removed](moved_camera_lower.json) · [Camera results](assets/moved_camera_lower.png) | Lower depth on **1,925 of 1,925** target pixels. |
| [Part retained](moved_camera_retained.json) · [Camera results](assets/moved_camera_retained.png) | Retained height on **1,855 of 1,925** target pixels. The **70** unresolved points sit near the perimeter, where the four after samples can span the edge. |
| [Part occluded](moved_camera_occluded.json) · [Camera results](assets/moved_camera_occluded.png) | A nearer surface on **1,925** target rays. The result is **unknown** and the lower flag is absent. The diagnostic comparison of raster-warped after depth reports a false lower surface on the same footprint. |
| [After depth missing](moved_camera_missing.json) · [Camera results](assets/moved_camera_missing.png) | All **1,925** target pixels are unresolved. The result is **unknown** and the lower flag is absent. |

Open the **ray_check** result. **Overlay** shows teal lower, blue retained, pink nearer and amber unresolved evidence on the before view. **Graphics** in Flyaround colors before points by evidence and shows measured after points in light gray. The occlusion project labels the warp comparison as a separate diagnostic branch.

Use bundled **SimpleBinPicking dev77 or newer**. The projected mode requires **after_bin_pose** from the acquisition. These examples use generated first-return depth, matching rectified intrinsics and image size, and known poses.

[Data and method notes](ATTRIBUTION.md) · [Measured software outputs](moved-view-study.json) · [Project and asset checksums](moved-view-sha256.json)
