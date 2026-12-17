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

The [generated tolerance control](contour_profile.json) uses aligned outlines
with an exact 6 px notch and 9 px protrusion. It passes at 10 px and flags both
features if you lower the limit to 5 px.

[All examples](../../README.md)
