# Calibrated height-map change volume

Open a project and select **Run once**. Both cases compare the same
current height map with a saved, sloped reference on a regular grid.
The declared pitch is 0.5 × 0.25 mm per cell and heights use 0.01 mm
per stored sample.

| Project | Coverage | Added | Removed | Net |
| --- | --- | --- | --- | --- |
| [Complete footprint](complete.json) | 4,264 / 4,264 | 108 mm³ | 24 mm³ | 84 mm³ |
| [Missing surface samples](missing.json) | 4,216 / 4,264 | Unavailable | Unavailable | Unavailable |

Select **Height change volume** and inspect **surface** in the native
point-cloud flyaround. Select **overlay** for the corresponding height
grid. Blue marks removed height, warm colors mark added height, and
amber marks unavailable cells. The second case reports 75 mm³ net on
its observed cells.

To use your own maps, replace the current/reference files with
registered single-channel height maps, preserve source pixel depth,
and enter the calibrated XY pitch and height conversion. A footprint
mask selects cells to integrate. A validity mask marks unmeasured
cells inside that footprint.

Copy the example folder with its assets to move it to another machine.
Save As keeps links to the input files.

These generated maps have known cell counts, cell area, and height
changes. Physical validation requires measured gauge data.
