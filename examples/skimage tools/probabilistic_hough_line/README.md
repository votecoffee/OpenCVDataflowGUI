# Trace a broken edge with probabilistic Hough

Open [probabilistic_hough_line.json](probabilistic_hough_line.json) and run
the project. Two blocks search the same upper horizontal edge using seed 0.
The selected region excludes the lower distractor.

**Allow 5 missing pixels** keeps two segments, 54 and 33 pixels long.
**Allow 6 missing pixels** bridges the six-pixel break and returns one
94-pixel segment. Inspect the segment coordinates or the drawn outlines
to compare the results.

The synthetic edge map and project were created by OpenCVDataflowGUI
contributors under the [MIT license](../../../LICENSE).
