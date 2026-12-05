# Open3D triangle mesh repair

Install the [Open3D extra](open3d-mesh-tools.md), then add **Open3D repair
triangle mesh** (`open3d.mesh_repair`) from **Optional packages → Open3D**.
Connect an indexed triangle mesh and choose the repairs to run.

| Setting | Behavior |
| --- | --- |
| Remove small faces | Removes triangles at or below **Minimum triangle area**, in squared mesh units. A floor of zero removes zero-area faces. |
| Remove duplicate faces | Keeps the first triangle for each set of three vertex indices, including duplicates with reversed winding. |
| Orient winding | Uses Open3D to give adjacent faces opposite directions along their shared edge. |
| Normal mode | Recomputes unit vertex normals from the repaired faces, preserves authored normals, or discards them. |

The block compacts unused vertices. It preserves retained coordinates, triangle
row order, RGB colors, texture coordinates, units and the frame. Expose
**Index map** for the source indices of the retained rows and the source faces
whose winding changed.

Winding repair uses a seed face for each connected surface. Use **Inspect
triangle mesh topology** to check whether a closed shell faces outward and
qualifies for volume. With **Orient winding** enabled, the block withholds
meshes with an edge shared by more than two faces or with nonorientable
surfaces. Undefined recomputed normals also withhold the mesh. The report
identifies the reason. Vertex and face budgets apply before native processing.

Try the [damaged-box example](<../examples/Optional packages/Open3D/mesh_repair/README.md>)
for a known repaired area and volume.
[Open3D triangle mesh API](https://www.open3d.org/docs/latest/python_api/open3d.geometry.TriangleMesh.html#open3d.geometry.TriangleMesh.orient_triangles)
