# PCB material color inspection

Open [project.json](project.json) and choose **Run All**.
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

## Correct color cast with separate reference patches

Open [reference_patch_balance.json](reference_patch_balance.json) and choose
**Run All**. **Balance color from reference patches** estimates a linear RGB
gain from three taught regions outside the inspected material zones. The
corrected image and its validity mask then go to the original Lab zone
recipe.

| Case | Corrected result |
| --- | --- |
| Global cast on the photographed board | Pass. The right solder-mask difference falls from 11.32 to 4.55 ΔE00. |
| Same cast with the wrong-color solder-mask edit | Fail. The right zone still measures 39.48 ΔE00. |
| Same cast with clipped glare | Fail. The lower zone still has only 50% usable pixels. |

Open [reference_patch_holds.json](reference_patch_holds.json) to review an
overexposed witness and a locally shadowed witness. The first has too few
usable reference pixels. The second estimates a gain that disagrees with
the other patches. Each hold records its reason and withholds the corrected
image.

Use the block with a fixed camera and stable reference patches that are
independent of the inspected material. Define each patch by its name,
rectangle and known or taught `linear_rgb` triplet in `[R, G, B]` order.
Read `observed_linear_rgb` in the **Report** on a nominal capture to teach
the triplets. Choose **sRGB** for encoded photos or **Linear** for samples
already normalized in linear light. Per-patch medians establish gain
estimates, then each estimate must agree with the median per channel. Wire
**Valid mask** with **Image** so the next block can exclude originally
clipped pixels and corrected values outside the output gamut.

These are controlled changes on real photographs from the existing
[VisA data source](SOURCES.md). Use
`build_reference_patch_balance.py --report` to rebuild both replays and
[compare raw and corrected readings](reference_patch_evaluation.json).
