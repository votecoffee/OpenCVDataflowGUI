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
