# Planar circle diameter

Open a project and run once. Select **Cloud / surface** for the native
Flyaround view and **Output / overlay** to view the fit plane directly.
Green marks supporting points. Orange marks points outside the plane band.
Red marks points outside the radial band. A fitted circle appears in blue
with a yellow diameter marker.

| Project | Expected result |
| --- | --- |
| [Tilted rim](tilted_rim.json) | Generated 24 mm circle with both types of exclusions. It clears the diameter limits and retains 181 of 206 input points. |
| [NIST circle](nist_circle.json) | Approximately 159.69772 mm from all 133 simulated coordinate-measurement points. |
| [NIST limited arc](nist_limited_arc.json) | Approximately 86.3° observed, below the 90° minimum. Diameter is unavailable. |

For a new part, connect a cloud of selected rim points in millimetres or
metres. Set the plane and radial bands in the cloud units, then review the
fit and arc before setting acceptance limits. Use a stable upstream edge
selection when the part is surrounded by other geometry. The diameter is
a least-squares estimate of the supported edge.

[Data attribution and reference comparison](SOURCES.md)
