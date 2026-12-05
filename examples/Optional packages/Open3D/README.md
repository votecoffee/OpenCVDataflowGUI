# Open3D voxel sampling and normals

For alignment, open the [three-way ICP comparison](registration/README.md).
For mesh cleanup, open [Remove disconnected mesh fragments](mesh_components/README.md).
For face cleanup and consistent winding, try [Repair a damaged triangle mesh](mesh_repair/README.md).

Install the [Open3D extra](../../../docs/open3d-cloud-tools.md) and open
[voxel_and_normals.json](voxel_and_normals.json). Press **Run**. Select each
block and inspect its point cloud and report.

- The source has 162 points in the `fixture` frame, with coordinates in millimetres.
- Sampling at 1 mm produces 81 centroids, each with two contributors.
- Hybrid normal estimation keeps all 81 centroids and orients their normals
  toward the viewpoint above the plane.
- The standard Measure point cloud block reports a centroid of `[0.5, 0.5, 10]` mm.

```powershell
opencv-dataflow-run "examples/Optional packages/Open3D/voxel_and_normals.json"
```

The colored plane is an original MIT fixture with known geometry and arithmetic.
`build_example.py` regenerates the saved graph and creates the fixture if missing.
