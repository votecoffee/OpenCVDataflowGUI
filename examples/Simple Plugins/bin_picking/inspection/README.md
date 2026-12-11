# SimpleBinPicking: inspection

Open a project below in OpenCVDataflowGUI. The app loads its Simple Plugin automatically.

Run in **Debug** and open **Result / overlay** on the jaw block. The clear
box shows a yellow taught grasp. The obstacle and unknown controls show
magenta measured collisions and amber unverified queries respectively.
The two real T-LESS cases reject the supplied pose and show its candidate
marker. Use **Cloud / graphics** to rotate the original plan in Flyaround.
To see a specific rejected or unknown alternative, open **Review completed
bin-picking evidence…**, select it, then click **Camera overlay…**. In the
[unknown clearance control](jaw_unknown.json), open **Clearance witnesses…**
and choose **Unknown sweep queries** to see the projected depth footprint
and reason for each retained query.

To try a follow-up capture, open [jaw_unknown.json](jaw_unknown.json) in
Debug, run once and pin the completed result. Keep this graph open and
copy the capture block's `depth_path` and `records_path` from
[jaw_clear.json](jaw_clear.json). Run once again and click
**Capture latest completed run**. In **Compare captures…**, select
reference candidate 0 and enable **Compare unknown rays from the same
stationary scene**. The control recovers all 33 retained queries and
reports zero measured collisions in the current capture.

Open **Camera rays…** to see the same queries in each camera. Green marks
queries verified by the second capture, amber marks queries still unknown,
and magenta marks any measured collision points retained in the second
capture. Scroll to zoom and drag to pan either image. **Export comparison…**
saves both full-resolution camera views, the orbit pair, and the reports.
Choose a query from the list or double-click near its marker to compare
its camera Z and 2 × 2 depth samples. In the reference control you'll see
missing returns at that footprint. The current control shows the four
measured returns that verify the ray. **Zoom to query** centers both views.
**Current ray status** filters the query list and both views by the second
capture's outcome. In this control all 33 queries are verified. With a
partial follow-up, **Still unknown** and the individual reasons help you
find the remaining gaps. Measured collision marks stay visible, and the
export includes the full comparison.

When a follow-up capture records collisions, choose **Measured collisions**
or double-click a magenta mark to see the original depth pixel and bin
coordinates of that point. **Zoom to collision** centers the current camera.

| Project | Entry point |
| --- | --- |
| jaw clear | [jaw_clear.json](jaw_clear.json) |
| jaw graphics off | [jaw_graphics_off.json](jaw_graphics_off.json) |
| jaw mesh | [jaw_mesh.json](jaw_mesh.json) |
| jaw obstacle | [jaw_obstacle.json](jaw_obstacle.json) |
| jaw real13 | [jaw_real13.json](jaw_real13.json) |
| jaw real3 | [jaw_real3.json](jaw_real3.json) |
| jaw unknown | [jaw_unknown.json](jaw_unknown.json) |
| suction good | [suction_good.json](suction_good.json) |
| suction holes | [suction_holes.json](suction_holes.json) |
| suction missing | [suction_missing.json](suction_missing.json) |
| suction real13 | [suction_real13.json](suction_real13.json) |

Original source, model and qualification notes are retained in the
[tool guide](../dev/README.md). Attribution also remains in the project comment blocks.
