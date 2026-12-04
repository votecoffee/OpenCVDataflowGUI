# Find, filter, and sort Hough lines

Open [hough_line.json](hough_line.json) and run it. The search region
excludes the far-right distractor. **Find angle-distance peaks** shows the
vote heatmap and draws finite spans on the input edge map.

The horizontal edge has 91 votes at row 28, and the vertical edge has 71
votes at column 46. **Keep spans ≥ 60 px** removes the short diagonal.
**Sort left to right** places the vertical line first, followed by the
horizontal line. Inspect the **Axes** and **Polar Lines** outputs to connect
each peak to the accumulator.

The synthetic edge map and project were created by OpenCVDataflowGUI
contributors under the [MIT license](../../../LICENSE).
