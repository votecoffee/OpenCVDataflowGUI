# Mesh surface area

Install the SimpleITK and scikit-image extras, open
[volume_mesh_surface_area.json](volume_mesh_surface_area.json), and run.
Each branch extracts one label's surface and passes the mesh to an area
block. Open the extraction result for a wireframe and check the **Area**
output of each measurement.

| Label and boundary policy | Triangles | Area (mm²) |
| --- | ---: | ---: |
| Interior label 1 | 8 | 3.25 |
| Edge label 2 with background padding | 8 | 3.25 |
| Edge label 2 using only in-grid crossings | 4 | 1.625 |

The two labels each occupy one voxel. At half-voxel spacing, the closed
mesh is an octahedron. Its six vertices lie half a voxel from the sample
center along each grid axis. The open edge mesh contains one half of that
surface. The mesh coordinates include the volume's origin and rotation.

The repository contributors provide the synthetic volume under the MIT
license. [build_example.py](build_example.py) regenerates the graph and
volume in a fresh destination.
