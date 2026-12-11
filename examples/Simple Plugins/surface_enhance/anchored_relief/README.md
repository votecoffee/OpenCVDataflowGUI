# Anchored relief

Open a project and run once. **Cloud / surface** shows the estimated
surface in the native Flyaround. **Output / overlay** shows the height
field, missing pixels in gray, disconnected pixels in amber, and the
datum cross. **Output / gradient_overlay** highlights where the
estimated height and observed normal slopes disagree.

| Project | Expected result |
| --- | --- |
| [Complete surface](complete.json) | 3,564 of 3,564 estimated heights on an analytic surface with non-square calibrated cells. |
| [Detached patch](detached.json) | 1,620 anchored heights. 162 cells in the missing band and 1,782 beyond it remain unavailable. |
| [Martine sphere](martine.json) | 3,247 of 3,249 heights estimated from acquired and orthographically resampled images. The difference from the fitted sphere is 1.07 mm RMS. |

Set grid pitch, physical frame and a known height datum for a new part.
You can choose the pixel visually with **Pick height datum…** after
running once with graphics enabled. Use a metric orthographic grid.
The estimated surface starts at the declared datum and uses the connected
pixels around it. A detached region needs its own datum.

[Data sources and comparison limits](SOURCES.md)
