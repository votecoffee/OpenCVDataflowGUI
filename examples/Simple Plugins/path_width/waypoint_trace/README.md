# Trace an ordered way through a mask

Open a project in OpenCVDataflowGUI, run once, and review each block's
image overlay and width trend.

| Project | What to check |
| --- | --- |
| [Loop routes](loop_routes.json) | Both blocks inspect the same image. The shortest route over the top passes with 100% coverage. The route through the lower waypoints captures the interruption and reports a 15.9 px gap. |
| [Weld section](weld_section.json) | Four ordered picks select an interior portion of an acquired weld. The saved route measures about 131 px mean width at full coverage using the existing weld settings. |

To reproduce the longer loop route, open **Configuration → Trace mask…**
from the lower route block and choose `assets/loop-mask.png`. Pick start
(50, 70) and end (170, 70). Select **Add waypoint** and click (76, 139)
then (144, 139). Preview the route and compare the numbered markers
with the [saved path](waypoints-route.png). Select a waypoint in the
picker to move or remove it. **Use route** makes one undoable path edit.
Preview the measurements, then Stage and Apply the recipe for future runs.

The tracer snaps each point to the chosen component's centerline and visits
the picks in their given order. It leaves the preview unavailable when the
choices would require retracing an earlier segment.

For the weld, open the training dialog and choose the supplied
`20230930_21h03m42s_B11_1_mask.png`. Use (105, 165) and (360, 166) as the
endpoints with waypoints (215, 165) and (290, 163). This recorded photo
and supplied mask illustrate route teaching. Independent weld width and
gap measurements remain open. [Published dataset](https://doi.org/10.6084/m9.figshare.25904014.v1)

## Credits

The weld image and mask are by Hyun Soo Kim, *Weld bead images and masks*,
Figshare v1, archived under the [MIT license](LICENSE-data.txt).
Their original member names and hashes are in [weld-source.json](weld-source.json).
The loop control and its graph use the [MIT license](LICENSE).
