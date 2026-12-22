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

## Check the opening rim

Open [radial_opening.json](radial_opening.json) and choose **Run All**.
The matcher transfers the taught center to the board. **Inspect radial
edges** searches from that center along 48 spokes. The first outward
brightness increase of at least 25 gray levels across a 1 px sample
span is the measured edge on each spoke. At least 80% of the spokes
must place the edge between 5 and 12 pose pixels from the taught center.

| Input | Dark-area check | Radial result |
| --- | --- | --- |
| VisA 0000 | Pass | Pass, 40 of 48 spokes in range |
| VisA 0621 | Pass | Pass, 47 of 48 spokes in range |
| Covered opening | Fail | Fail, 12 transitions detected and zero in range |
| Oversized dark patch | Pass | Fail, 48 transitions detected and zero in range. Median detected radius is 14.50 px. |

The filmstrip marks accepted edge hits in green and out-of-range hits
in red. The radius guides follow the pose. **Report** lists the status
of every spoke, including missing and unobserved samples. Run
**Results → Validation image sets → PCB radial opening controls**
to verify the four ticket outcomes.

Use **First** for the first qualifying edge encountered outward, or
**Strongest** when nearby weaker transitions should be ignored. The
search interval and the allowed radius band are separate settings.
The reported edge coordinate is the midpoint of the two compared
samples. A connected mask or region must cover the complete sampled
spoke for it to count as observed.

The oversized control adds a 15 px dark disc to the second photograph.
The replay measures apparent image geometry in pose pixels. Physical
hole dimensions and station tolerances require camera calibration.
[Source and edit provenance](radial_opening_provenance.json).
Run `python examples/applications/pose_inspection/build_radial_opening.py`
to rebuild from the bundled source photos and match recipe.
