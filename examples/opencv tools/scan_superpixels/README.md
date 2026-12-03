# ScanSegment superpixels

Open [segment_panel.json](segment_panel.json) and select **Run Once**. The
graph segments a 320 × 240 synthetic inspection panel, checks whether
superpixel boundaries cover the known insert outlines, and rebuilds a
mask from label IDs whose centroids lie on the rectangular insert. The
panel and reference boundary PNGs are original fixtures covered by the
repository license.

A one-slice run requests **160** superpixels and emits **151**. All known
outline pixels fall within **2 px** of a detected boundary. The label
filter keeps **40** superpixels and reconstructs a **20,564-pixel** mask.
The mask follows complete superpixels that meet the centroid selection.
The edge comparison's recall measures coverage of the known outlines,
while precision also counts the subdivisions within each insert.

## Using the block

**ScanSegment superpixels** accepts byte grayscale, RGB, BGR, or Lab inputs.
Grayscale and RGB/BGR are converted to Lab for native segmentation.
Target count is approximate. Choose the number of slices, whether to merge
small clusters, and whether to emit thick boundaries. One slice is the default
for repeatable IDs. Measure or filter labels within each run when using
multiple slices.

Labels are positive int32 IDs on the source pixel grid. Zero marks unassigned
or excluded pixels. A mask or region restricts published labels and boundaries
after full-image segmentation. The report includes the requested count,
observed label counts, and the number of unassigned selected pixels. With
merging disabled, OpenCV reports a count of zero and the block counts observed
positive label IDs directly.

Native work runs in a timed child process. The **Report** shows the native
segmentation and contour time, about 3 ms on one run of this fixture.
The block timing includes worker startup and result transfer. [OpenCV ScanSegment source](https://github.com/opencv/opencv_contrib/blob/5.0.0/modules/ximgproc/src/scansegment.cpp)
