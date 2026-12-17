# Cloud to height map and volume

Open [project.json](project.json) and choose **Run once**. The primary
project rasterizes a measured T-LESS point cloud and a plane fitted to the
visible table, using the same 1.25 mm grid for both. Two volume blocks share
the scan and datum. The second footprint extends the first across a gap in
the recorded depth.

In either volume block, open **overlay** to find the measured cells in blue
and the unavailable cells in amber. Open **surface** in Flyaround to see
which points contributed, and inspect **report** for the footprint,
coverage, observed totals, and complete totals.

| Project | Expected result |
| --- | --- |
| [Complete control](complete.json) | 1,512 measured footprint cells. Added 26.25 mm³, removed 6 mm³, net 20.25 mm³. |
| [Incomplete control](ambiguous.json) | 20 missing and 12 mixed-height cells. The observed net is 17.25 mm³ over 1,480 cells. Complete volume is unavailable. |
| [Acquired T-LESS scan](project.json) | Fully observed patch: 400/400 measured cells, 31.44 cm³ toward the camera from the fitted table. Extended patch: 590/975 measured cells, 44.96 cm³ over observed cells, complete total withheld. |

Volume is integrated along camera Z over the selected XY footprint. The measured
part surface is closer to the camera than the table, so the report shows this
as negative `net` or positive `removed` in mm³. The estimate describes the
visible surface relative to the fitted datum. The scan provides no independent
volume measurement or evidence of the hidden underside.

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
