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


## Check small color patches

Open [local_color.json](local_color.json) and choose **Run All**. The
right solder-mask zone keeps its 7 ΔE00 whole-zone limit and 80% coverage
requirement. A 4 × 2 tile grid checks local color against a separate limit
of 22 ΔE00 using the same taught Lab reference.

| Input | Whole-zone ΔE00 | Usable zone pixels | Tile result |
| --- | ---: | ---: | --- |
| Teaching photograph | 0.00 | 260/260 | Pass, worst tile 5.73 |
| Separate photograph | 3.81 | 260/260 | Pass, worst tile 18.86 |
| Small amber patch | 5.95 | 260/260 | Fail, one tile at 29.42 |
| Small glare patch | 4.33 | 230/260 | Fail, one tile has zero usable pixels |

Open the ToolBlock's **Report** and expand **Right solder mask → local**
to find each tile's source-pixel rectangle, coverage and color difference.
The filmstrip draws the affected tile in red for wrong color and amber
for insufficient coverage. Both edited views still pass the whole-zone
limits, including 88.46% usable coverage in the glare view.

Enable this per zone with
`"tiles": {"grid": [4, 2], "maximum_delta_e": 22}` in the **Zones** recipe.
Choose a grid that gives each tile enough pixels to represent the surface.
The tile threshold in this replay is illustrative and the two defect
controls are edits of the same real photograph.

Choose **PCB local color controls** in **Results → Validation image
sets** to verify the outcomes. Run `build_local_color.py` in the app
environment to rebuild from the bundled capture.
[Edits and source hashes](local_color_provenance.json).

## Check color uniformity within a zone

Open [color_uniformity.json](color_uniformity.json) and choose **Run All**.
The right solder-mask zone adds a 12 L* standard deviation limit. Its whole-zone
color limit remains 7 ΔE00, and each of its eight tiles retains a 22 ΔE00 limit.

| Input | Whole-zone ΔE00 | Highest tile ΔE00 | L* standard deviation | Verdict |
| --- | ---: | ---: | ---: | --- |
| Teaching photograph | 0.00 | 5.73 | 6.11 | Pass |
| Separate photograph | 3.81 | 18.86 | 9.85 | Pass |
| Mild alternating lightness | 3.92 | 18.91 | 10.54 | Pass |
| Strong alternating lightness | 4.66 | 18.99 | 15.23 | Fail for uneven L* |

All 260 pixels remain usable in the right zone in each case. The two edits
lighten and darken alternating pixels. The local averages stay within
tolerance even when the pixels themselves are less uniform. The filmstrip
marks the failed zone as uneven. Open **Check PCB mean, local color and
uniformity → Report** to inspect `standard_deviation_lab` and
`stddev_exceeded_channels`.

Add `"maximum_lab_stddev": [12, null, null]` to an individual zone to check L*
variation. The array is in `[L*, a*, b*]` order. Use `null` for channels you
do not want to judge. A value exactly at the limit passes. Standard deviation
uses the same usable pixels as the zone mean.

Choose **PCB color uniformity controls** in **Results → Validation image sets**
to verify the four outcomes. The 12 L* limit demonstrates the rule on controlled
edits of a real photograph. Run `build_color_uniformity.py` in the app environment
to regenerate the companion. [Edit details and hashes](uniformity_provenance.json).
