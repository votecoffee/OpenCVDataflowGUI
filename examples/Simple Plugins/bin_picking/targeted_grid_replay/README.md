# Review a six-pick unload

Inspect how each recorded placement changes the selected part footprint and whether measured parts still remain in the bin. The two projects replay three two-high stacks of T-LESS model 13 from the overhead camera in Gazebo.

| Project | What to look for |
| --- | --- |
| [Unstack top parts](unstack_top_parts.json) · [Result images](assets/unstack_top_parts.png) | In picks 1–3, the selected tops drop in height and a lower part remains visible within each old footprint. |
| [Finish unloading](finish_unloading.json) · [Result images](assets/finish_unloading.png) | In picks 4–5, the selected tops drop and other parts stay in the bin. After pick 6 the occupancy block observes an empty floor. |

1. Open either project and choose **Run All**. Each row uses one recorded before/after pair.
2. Open **Check picked footprint → overlay** in Results. Teal marks the before-target pixels with a measured lower return. **Selected top mask** shows the input region computed from before depth and the recorded vision top fit.
3. Open **Check whether the bin is empty → overlay**. Blue marks measured foreground, teal verified floor, amber missing floor depth and red disagreement. Both check blocks have a **graphics** output for Flyaround.

| Pick | Lower target pixels | Lower pixels still seeing foreground | After-bin occupancy |
| --- | ---: | ---: | --- |
| 1 | 201 / 201 | 97 | Occupied |
| 2 | 211 / 211 | 143 | Occupied |
| 3 | 202 / 202 | 99 | Occupied |
| 4 | 176 / 176 | 0 | Occupied |
| 5 | 186 / 186 | 0 | Occupied |
| 6 | 185 / 185 | 0 | Observed empty |

The mask is made from before depth, the rotation and dimensions of the recorded top fit, and its height tolerance. The unmasked comparison reports unknown on picks 1–5 because other previously measured foreground remains or changes. The targeted comparison and occupancy use one unchanged calibration for each pair. Neither depth result measures grasp or release success. The simulator's separate release observations are included in the study for comparison.

The projects use the bundled **SimpleBinPicking dev74** and saved local files. Run All replays the files without connecting to the simulator or equipment.
To move or share the example, copy this folder with its `assets` directory. A Save As to another folder copies the sealed recipes and keeps ordinary camera image references pointed at the source files.

[Dataset and robot imagery attribution](ATTRIBUTION.md) · [Measurements and source hashes](grid-replay-study.json) · [Project and asset checksums](grid-replay-sha256.json)
