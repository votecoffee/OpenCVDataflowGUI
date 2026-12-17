# Contour profile tolerance

Open [project.json](project.json) and click **Run once**. The graph traces
the outsides of two publisher-annotated weld beads on separate 448×448 real
photographs. Compare the reference in amber with the sample in green and
review the out-of-limit locations in red. The saved 25 px screen fails with
a 34 px maximum deviation and about 20.4 px RMS.

The contours are compared in their native pixel grids. A position or view
change contributes to that deviation. This is a useful registration check
before comparing part shape against a physical tolerance.

**Contour profile tolerance** is in **Inspection → Measurements**. It samples
each closed boundary against the other and reports signed distances in both
directions. Positive is inside the opposite outline, and negative is outside.
For real inspections, use **Same frame** when the contours share an acquisition
frame. Use **Pixel grid** for different images only after the registration
and scale are known. A distance exactly at the limit passes.

[Hyun Soo Kim's weld images and evaluation masks](<../../Simple Plugins/path_width/weld_bead/SOURCES.md>)
are MIT-licensed. This project traces the original masks directly so automatic
segmentation does not introduce another source of deviation.

## Separate a camera shift from a contour error

Open [registration_replay.json](registration_replay.json) and click **Run once**.
The replay shifts one real weld photograph and its publisher label by
`(−18, +12)` px. **Estimate translation from plate texture** uses only a
background patch below the bead. The block emits a correction near
`(+18, −12)` px, which the next block applies to the shifted label with
nearest-neighbor sampling.

| View | Maximum deviation | RMS | Result at 3 px |
| --- | ---: | ---: | --- |
| Before registration | 21.63 px | 13.24 px | Fail |
| After ECC | <0.01 px | <0.01 px | Pass |

Open the two **Show the outlines** block results to see the raw and aligned
profiles on their corresponding photographs. ECC must reach a coefficient of
0.98 before the correction flows to the outline check. Set **Maximum
iterations** to 1 to reproduce a low-correlation result. The raw comparison
remains available, and the aligned branch has no result for that run.

The original color and annotation pixels are packed losslessly into a single
PNG so the photo and label share a ticket and pixel grid. The label is carried
in alpha and is used only for the contour comparison. The only scene change
is the software translation. The control verifies geometric compensation
with this recorded texture. Different welds and acquisitions need an
independent station datum and a qualified measurement tolerance.
[Data and license](<../../Simple Plugins/path_width/weld_bead/SOURCES.md>) ·
[Rebuild the replay](build_registration_replay.py).

The [generated tolerance control](contour_profile.json) uses aligned outlines
with an exact 6 px notch and 9 px protrusion. It passes at 10 px and flags both
features if you lower the limit to 5 px.

[All examples](../../README.md)
