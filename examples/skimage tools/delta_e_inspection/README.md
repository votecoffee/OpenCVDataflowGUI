# Lab color difference map

Open [delta_e_inspection.json](delta_e_inspection.json) and run the graph. It
crops a reference and sample from the two halves of an original synthetic
chart. The paired crops are aligned by pixel index. The sample has a small
color shift on the orange swatch and a stronger shift in a 24 × 24 patch on
the blue swatch.

The default method is **CIEDE2000** with a pixel tolerance of 2. Inspect
**Inspect color agreement** for the raw map, heatmap, and over-limit mask.
The expected maximum Delta E is about 29.88 and the expected over-limit
area is 576 of 13,824 pixels (4.17%). The project passes because the allowed
fraction is 5%. Lower it to 4% to see a valid inspection failure with the same
measurements. Change the method to compare CIE76 and CIE94 on the same pixels.

The original synthetic chart is provided by OpenCVDataflowGUI contributors
under the repository's MIT license. [build_example.py](build_example.py)
regenerates the project and chart in a fresh destination.
