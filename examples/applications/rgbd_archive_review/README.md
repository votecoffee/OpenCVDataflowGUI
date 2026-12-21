# Verify an RGB-D point-cloud archive

Open [project.json](project.json) and select **Run once**. The graph loads an
organized `binary_compressed` PCD from a real T-LESS PrimeSense capture. It
projects the archived points back through the camera intrinsics and checks
that every expected measured pixel is present at the original depth. The job
runs offline with the built-in toolbox.

| Project | What to look for |
| --- | --- |
| [project.json](project.json) | **PASS**. All 18,234 expected measured pixels are verified. |
| [missing_returns.json](missing_returns.json) | **FAIL**. The missing-pixel overlay marks 9,122 deliberately removed returns. The source photograph, depth and expected mask are the same in both runs. |

1. Select **Load compressed organized PCD** and open **Flyaround** to inspect
   the measured XYZ and RGB. Missing grid cells remain holes.
2. Select **Return PCD points to the camera grid** to see the projected RGB and
   the counts for covered, verified, and occluded samples.
3. Select **Check all measured returns** for the overlay on the original
   photograph and exact missing and extra pixel counts. A point contributes to
   the comparison only when it agrees with the original depth within 0.01 mm.
   This tolerance checks interchange fidelity against the recorded depth.

The ready-to-run project only reads bundled data. To export your own cloud, use
**Save PLY / PCD point cloud** (`output.cloud`) with a new `.pcd` path. Select
**binary_compressed** and **source_pixels** to keep the organized grid. For a flat
cloud, use **unorganized**.

Copy the complete example folder to run it elsewhere. The [source and license](SOURCES.md)
identify the exact capture and derivatives. See [PCD interchange](../../../docs/vision-3d.md#point-cloud-file-interchange)
for supported fields and bounds.
