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


## Check for a localized rim defect

Open [radial_continuity.json](radial_continuity.json) and choose **Run All**.
This replay adds a **Maximum defect arc degrees** limit of 30° to the
existing radius and 80% spoke checks.

| Input | In-range spokes | Longest observed defect | Final ticket |
| --- | --- | --- | --- |
| VisA 0000 | 40 of 48 | 30° | Pass at the limit |
| VisA 0621 | 47 of 48 | 7.5° | Pass |
| Localized edit of VisA 0621 | 41 of 48 | 45° across 0° | Fail for a continuous rim defect |

The edit leaves enough in-range spokes to pass the overall count. Six
adjacent spokes still form a single defective arc. The filmstrip draws
that arc in red. In the block's **Report**, open **continuity** to see
each arc's starting angle, span and spoke count.

One spoke represents 360° divided by the number of spokes. Adjacent
**missing** and **outside radius** spokes form a defect arc. Masked or
off-image spokes form separate **unobserved** arcs. Use **Maximum
unobserved arc degrees** to fail on a continuous gap in evidence. Both
limits default to 360° so existing jobs retain their verdicts.

Run **PCB rim continuity controls** from **Results → Validation image
sets** to verify the three expected ticket outcomes. The local dark
sector is a documented edit of the second photo.
[Source and edit provenance](radial_continuity_provenance.json).

## Check the fitted center against the taught datum

Open [rim_center.json](rim_center.json) and choose **Run All**. The board
matcher transfers the taught datum to each image. **Inspect radial edges**
supplies rim points to **Fit circle or arc**, which fits a circle and checks
its center against that datum using an illustrative 1.5 px limit.

| Input | In-range spokes | Center offset | Verdict |
| --- | ---: | ---: | --- |
| VisA 0000 teaching photograph | 40/48 | 0.10 px | Pass |
| VisA 0621 separate photograph | 47/48 | 0.66 px | Pass |
| Centered aperture edit | 48/48 | 0.17 px | Pass |
| Aperture moved 3 px right | 48/48 | 3.10 px | Fail for center position |

Both edits use the same 9 px drawn aperture radius. The fitted circles have
similar radii, and both pass the radius and fit-error limits. The filmstrip
shows the measured circle, the taught cross and the line between centers.
Open **Fit rim and check its taught center → Measurements** for the signed
X/Y offset, its length and the reference coordinates. The fitted geometry
remains available for review on a position failure.

Connect the fitting image and the board's **Pose** to **Reference pose**.
Use **Maximum center offset** to set an inclusive limit in fitting-grid pixels.
Choose **PCB rim center controls** in **Results → Validation image sets** for
the four saved verdicts. The two controlled aperture edits qualify
the software decision in this image grid. Physical dimensions need a calibrated
imaging setup. [Source and edit provenance](rim_center_provenance.json).
Run `build_rim_center.py` to regenerate the companion.
