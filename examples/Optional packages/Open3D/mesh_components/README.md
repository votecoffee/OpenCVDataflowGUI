# Remove disconnected mesh fragments

Open [remove_mesh_fragments.json](remove_mesh_fragments.json) and run it with
the [Open3D extra](../../../../docs/open3d-mesh-tools.md) installed.

The input has a 200 mm² panel and two fragments covering 4 mm² and 2 mm².
The 2 mm² fragment touches the panel at one vertex. The block measures three
components because triangles must share an indexed edge to connect.

With **Minimum faces** set to 2 and **Minimum area** set to 20 mm², only the panel
passes both thresholds. The component preview outlines the discarded faces in
orange. The downstream topology block independently measures the retained
200 mm². Inspect **Components** and **Index map** to see the original face and
vertex rows.

Try **Largest face count** to select the 4 mm² fragment. Its four triangles
outnumber the panel's two. **Largest area** selects the panel.

```powershell
opencv-dataflow-run "examples/Optional packages/Open3D/mesh_components/remove_mesh_fragments.json"
```

The PLY fixture and project are original MIT work. `build_example.py`
regenerates the graph and creates the fixture if it is missing.
