# Pose-relative mounting-hole inspection

Open [project.json](project.json) and choose **Run all**. SimplePatternMatch
registers the PCB from the surrounding board geometry. **Follow the hole in
board coordinates** puts a seven-pixel-radius circle at the transferred datum.
Inside that circle, the inspection looks for one connected dark patch of at
least 100 px² using a grayscale cutoff of 115.

| Frame | Board-relative check | Fixed-camera comparison |
| --- | --- | --- |
| VisA 0000, teaching photograph | Opening detected, 142 px² | Opening detected |
| VisA 0621, separate photograph | Opening detected, 149 px² | No qualifying patch |
| Covered-hole control, edited from 0621 | Opening missing, ticket fails | No qualifying patch |

Select **Check for one dark opening** to review the component area and count.
The filmstrip shows the transferred region, component graphics and ticket
verdict. **Compare with a fixed-camera inspection** uses the same segmentation
and area threshold at the teaching image's fixed coordinates. This comparison
is for display. The moving inspection supplies the ticket verdict.

The recipe excludes a 24-pixel-radius neighborhood around the inspection
point from matcher training. The covered control changes only the opening
and keeps the surrounding registration features. The check measures dark
appearance in the prepared image grid. The measured pixel area depends on the
image scale and cutoff.

```powershell
opencv-dataflow-run examples/applications/pose_inspection/project.json --all-images
```

The headless replay reports two passes and one intentional failure. For a
scored check, run **Results → Validation image sets → PCB mounting-hole
controls**. It checks both normal views and the covered control's failure reason.
The application loads its bundled matcher automatically. The [original synthetic
region fixture](synthetic_region.json) retains the editable geometric
reference, offset, circle, local mask and histogram.

[Source credit and preparation](SOURCES.md)
