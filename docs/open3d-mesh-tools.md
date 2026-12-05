# Open3D mesh components

Install the optional Open3D backend in the application's Python environment.

```powershell
python -m pip install ".[open3d]"
```

In **Optional packages → Open3D**, add **Open3D mesh components**
(`open3d.mesh_components`). Connect an indexed triangle mesh from **Load
triangle mesh** or a reconstruction block. Open3D groups triangles by shared
indexed edges and measures the area of each group. A shared vertex alone
does not join components. [Open3D triangle mesh API](https://www.open3d.org/docs/latest/python_api/open3d.geometry.TriangleMesh.html#open3d.geometry.TriangleMesh.cluster_connected_triangles)

| Selection | Mesh output |
| --- | --- |
| Inspect | Entire input mesh, including unused vertices. |
| Thresholds | Components that meet both inclusive limits for face count and area. |
| Largest area | Component with the greatest surface area. |
| Largest face count | Component with the most triangles. |
| Component ID | Component at the supplied zero-based ID. |

IDs follow the order of the first face in each component. Ties for the largest
component select the lowest ID. Area is in squared input units. The filtered
mesh keeps original face order, winding and vertex coordinates, with unused
vertices compacted after removal. Frames, units, RGB colors, normals and
per-vertex texture coordinates are preserved.

The report includes input and retained area and counts, plus measurements of
the first 16 components. Expose **Components** for a full column-oriented table.
The row number is the component ID. **Index map** gives the component ID for
each input face and the original indices for retained faces and vertices. When
a selection is empty, the block reports zero retained area and emits no mesh.

Input budgets cover vertices, faces and native edge adjacency. A high-incidence
edge can produce quadratic work, so the block aborts before native clustering
when the estimated adjacency visits exceed six million.

Try the [panel cleanup example](<../examples/Optional packages/Open3D/mesh_components/README.md>).
It feeds the filtered mesh into the existing topology tool for an independent
area measurement.

For duplicate faces, broken winding, or vertex normals, use
[Open3D mesh repair](open3d-mesh-repair.md).
