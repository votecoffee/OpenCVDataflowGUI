# View an OBJ as points and triangles

Open [the project](obj_points_and_triangles.json) and click **Run**. One
[triangulated OBJ collar](assets/inspection_collar.obj) drives both representations.

- **Load the triangulated collar** emits the triangle mesh and a report with
  **576 vertices** and **1,152 triangles**. Open **Mesh wireframe** in Results
  to see the connections between samples.
- **View mesh vertices as yellow points** emits the same vertex positions
  in the same order, with no connectivity. Pop out the **Cloud** and use
  Flyaround to inspect the bore and the lobed outer rim. The render block
  provides a still view of the samples.
- The mesh and cloud use millimeters in the same `collar` frame. The OBJ
  has no per-vertex colors, so the conversion uses its yellow RGB fallback.
  Connect **Save triangle mesh (OBJ / PLY)** for triangle geometry or
  **Save PLY / PCD point cloud** for point positions and color.

Adapted from [the OpenCV point-cloud and mesh sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/point_cloud.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). This project uses a small original mechanical
fixture in place of the sample's teapot and the app's point viewer and wireframe
preview in place of the native sample windows.

## Fixture

The OBJ is original geometry under the repository's MIT license. A ring with
72 sample positions is repeated along eight cross-section levels to form the
outer grip, shoulder, bore, and bottom. Each quad between adjacent rings is
stored as two triangles.

SHA-256 for the OBJ with line endings normalized to LF 14fba1daab280655d00d5299d97cefe6a63578543e7d55cc6bd9f14df200237f
