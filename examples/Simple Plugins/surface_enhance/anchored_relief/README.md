# Anchored relief

Open [project.json](project.json) and click **Run once** to compare two
reconstructions of the same calibration sphere. The top row uses the
original twelve light views. The bottom row withholds a three-column
strip in every view. Both rows use the same 0.6 mm grid, lighting recipe,
height datum, and 90% coverage requirement.

Double-click **Cloud / surface** in the block's Results tab to open
the native Flyaround. Compare **Output / overlay** to find the gray
strip of missing observations, the amber patch with measurable normals
but no connection to the datum, and the datum cross.
**Output / gradient_overlay** shows the disagreement between estimated
height and observed normal slopes.

| Project | Expected result |
| --- | --- |
| [Complete surface](complete.json) | 3,564 of 3,564 estimated heights on an analytic surface with non-square calibrated cells. |
| [Detached patch](detached.json) | 1,620 anchored heights. 162 cells in the missing band and 1,782 beyond it remain unavailable. |
| [Martine sphere](project.json) | Original: 3,247 of 3,249 heights (99.9%, pass). The difference from the fitted sphere is 1.07 mm RMS. Withheld strip: 1,937 heights (59.6%, below the coverage requirement), 173 unavailable cells including the original two, and 1,139 disconnected cells. The height raster keeps unknown cells as NaN and the Flyaround omits them. |

Set grid pitch, physical frame and a known height datum for a new part.
You can choose the pixel visually with **Pick height datum…** after
running once with graphics enabled. Use a metric orthographic grid.
The estimated surface starts at the declared datum and uses the connected
pixels around it. A detached region needs its own datum.

[Data sources and comparison limits](SOURCES.md)
