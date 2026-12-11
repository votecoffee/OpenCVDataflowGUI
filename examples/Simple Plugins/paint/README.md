# SimplePaint examples

Open a project from the current DataflowGUI checkout and use **Run once** in
Debug. The app loads SimplePaint automatically. Open the result's point-cloud
thumbnail for **Flyaround** to see the nozzle paths and sampled coverage.

| Project | Expected preview |
| --- | --- |
| [Flat panel raster](flat_raster/project.json) | 4 spray segments and 96.9% sampled coverage |
| [Inclined panel crosshatch](inclined_crosshatch/project.json) | 22 spray segments and 92.8% sampled coverage |

Both projects use generated geometry and run offline. For a load or version
message, see [launcher troubleshooting](../README.md#if-a-project-reports-a-missing-plugin-or-invalid-ports).
