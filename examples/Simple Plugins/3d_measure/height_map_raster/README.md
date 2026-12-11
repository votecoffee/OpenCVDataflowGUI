# Cloud to height map and volume

Open a project in OpenCVDataflowGUI and choose **Run once**. Inspect
the **surface** thumbnail for a native flyaround, **overlay** for
coverage, and **report** for the values behind the graphics.

| Project | Expected result |
| --- | --- |
| [Complete control](complete.json) | 1,512 measured footprint cells. Added 26.25 mm³, removed 6 mm³, net 20.25 mm³. |
| [Incomplete control](ambiguous.json) | 20 missing and 12 mixed-height cells. The observed net is 17.25 mm³ over 1,480 cells. Complete volume is unavailable. |
| [Acquired T-LESS scan](tless_coverage.json) | Measured first-return cloud. Inspect the gaps and mixed-height cells around object edges. This project demonstrates raster coverage for a single acquisition. |

Set grid origin at the first cell center and pitch in the incoming
cloud’s units. Set the allowed Z span to flag cells where samples span
different heights. The **overlay** shows height from blue through green,
mixed-height cells in amber, and missing cells in dark gray. Select
**negative_z** when the desired view is from low to high Z, as with depth
from the T-LESS camera. Height values still follow the original Z axis.

To measure change, first register both clouds to a common coordinate frame.
Use the same grid settings and wire each **height** with its **grid**
calibration into **Height Map Volume**. The analytic controls use a
rectangular footprint mask on that grid. The first surface can estimate
volume change over the selected visible footprint. Hidden geometry would
require additional measurements.

[Dataset attribution and changes](SOURCES.md)
