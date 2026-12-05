# Open3D point-cloud tools

Install the optional backend in the application's Python environment from the
repository root.

```powershell
python -m pip install ".[open3d]"
```

Find these tools under **Optional packages → Open3D**.

| Block | Type ID | When to use it |
| --- | --- | --- |
| Open3D voxel downsample | `open3d.voxel_cloud` | Reduce point density at a known physical spacing while keeping a centroid for each occupied voxel. |
| Open3D estimate cloud normals | `open3d.cloud_normals` | Add unit surface normals to a cloud for inspection or registration. |
| Open3D ICP registration | `open3d.icp` | Refine a rigid alignment between two scans and verify support for the pose. |

## Downsample a cloud

Connect a point cloud and set **Voxel size** in its units. Choose **Cloud bounds**
to place the grid at the cloud minimum minus half a voxel. Choose **Frame origin**
for a grid shared by multiple scans in the same coordinate frame. The output is
ordered by the first input row that contributed to each voxel. Expose **Voxel
counts** to see the number of contributors to each output row.

The block preserves the frame, units, ticket and cloud metadata. It averages
RGB, intensity and confidence over their known contributors. Centroids have
no individual source row or pixel correspondence. **Normal policy → Average**
averages and normalizes input normals. Use consistently oriented normals for
this setting. Opposing normals that cancel raise a validation error.

## Estimate normals

Choose **KNN** for a fixed-size nearest-neighbor search or **Hybrid** to bound
it by a physical radius as well. Use **Direction** to align normals with an
axis or **Viewpoint** to aim them toward a camera position. Both use the
cloud's coordinate frame. With **None**, the sign of a normal is unspecified.

Rows whose neighborhoods lack a unique fitted normal are omitted. The report
counts omitted rows and the block fails if no supported rows remain. Retained
rows keep their coordinates, colors, pixel correspondences and point attributes.
Both tools bound input size before allocating native buffers and return the
app's standard point-cloud type for previews and downstream tools.

Try the [colored plane project](<../examples/Optional packages/Open3D/README.md>).
The CPU paths were exercised with Open3D 0.20.0 on Windows x64 and Python 3.14.
[Open3D PointCloud API](https://www.open3d.org/docs/latest/python_api/open3d.geometry.PointCloud.html)

## Refine a rigid pose

Connect a moving **Source** and a fixed **Target** in the same length units.
Supply an approximate source-to-target **Initial pose** when their frames are
already mapped by calibration or another matcher. An unwired input seeds ICP
with the identity matrix. Use **Correspondence radius** for the search distance
in those units.

**Point to point** fits XYZ matches. **Point to plane** needs target unit
normals and supports L2, Huber and Tukey loss. Set the robust loss scale in
cloud units. Set the iteration cap and Open3D fitness and RMSE stopping
thresholds to control native refinement.

The final candidate must satisfy both overlap thresholds, the minimum
reciprocal pair count and the minimum constraint ratio. Set a maximum
independent inlier RMSE when the application has an error limit. Exact
nearest-neighbor ties count toward overlap and are excluded from reciprocal
pairs. These tests measure local support around the candidate. Repeated
geometry can produce multiple well-supported alignments. Failed gates retain
the report and withhold the pose and aligned cloud.

The **Report** distinguishes Open3D's native fitness and RMSE from the
independent metrics used for acceptance. The native RMSE is unavailable when
there are no correspondences. Expose **Inliers** to get source and target row
indices and per-pair distances. Green preview points are reciprocal matches,
blue points have a unique one-way match, amber points have a tie, and gray
points are outside the search radius. Cancellation takes effect after a native
ICP call returns.

Try the [known-pose comparison and benchmark](<../examples/Optional packages/Open3D/registration/README.md>).
[Open3D ICP API](https://www.open3d.org/docs/latest/python_api/open3d.pipelines.registration.registration_icp.html)
