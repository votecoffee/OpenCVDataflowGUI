# Repair a damaged triangle mesh

Install the [Open3D extra](../../../../docs/open3d-mesh-repair.md) and open
[repair_box.json](repair_box.json). Run the graph and inspect the repair and
topology reports.

The original 4 × 3 × 2 mm box fixture contains two extra copies of a face,
one reversed face on a side, one zero-area triangle and an unused vertex.
Repair retains the 12 box triangles and eight vertices, fixes the winding,
and recomputes unit vertex normals. The existing topology tool checks the
result and measures **52 mm²** of area and **24 mm³** of volume.

```powershell
opencv-dataflow-run "examples/Optional packages/Open3D/mesh_repair/repair_box.json"
```

The source PLY and its graph are original MIT work.
`build_example.py` regenerates the graph and creates the fixture if missing.
