# PCB material color inspection

Open [pcb_color_inspection.json](pcb_color_inspection.json) and choose **Run All**.
The project checks two solder-mask areas and one molded package against Lab
references taught on a VisA PCB photograph. The filmstrip shows green and red
zone outlines. Double-click a filmstrip image to inspect the individual zones.

| Image | Expected result |
| --- | --- |
| `visa-pcb2-0000.png` | Pass. This is the capture used to teach the references. |
| `visa-pcb2-0621.png` | Pass. The separately captured board measures about 3.81, 5.55 and 2.29 ΔE00 against limits of 7, 8 and 7. |
| `wrong_solder_mask.png` | Fail. The edited right solder mask measures about 38.64 ΔE00 with full usable coverage. |
| `glare_lower_mask.png` | Fail. Only half the lower zone is usable, below the required 80%. The result has no ΔE value for that zone. |

The **PCB material color controls** validation set checks the four final
verdicts and the two edit-specific failure reasons. Open the ToolBlock's
`report` output to see coverage, mean Lab, standard deviation and ΔE for
each zone. The other zones remain visible when one fails.

## Adapt it to another inspection

Import the [reusable ToolBlock](toolblocks/pcb_color_inspection.toolblock.json)
and connect an image in your fixture's pixel grid. Set each rectangle
`[x, y, width, height]`, its reference `[L*, a*, b*]`, and its maximum ΔE.
Use **Measure Lab color** on a reference capture to teach those values. You can
apply a same-grid mask or region to all zones and tune the usable-pixel
limits. The default application uses CIEDE2000 and accepts L* from 5 to 95.

Keep lighting, exposure, white balance and part alignment consistent. If the
part moves, register the input to the taught pixel grid before the ToolBlock.
The example thresholds are specific to this small image replay. They have no
colorimeter or production inspection qualification. The [source notes](SOURCES.md)
identify the unchanged photographs and both edits.

Run `build_example.py` in the application environment to rebuild the replay
assets, saved project and portable ToolBlock from the repository's source photos.
