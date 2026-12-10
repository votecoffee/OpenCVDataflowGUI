# Fixed and floating flood fill

Open [flood_fill_ranges.json](flood_fill_ranges.json) in OpenCVDataflowGUI.

Run once and compare **Paint fixed fill** and **Paint floating fill**. Both start at pixel (36, 74), use four-connected neighbors and have lower and upper differences of 3 intensity levels. The fixed branch compares every candidate with the seed. The floating branch advances through the gradual color ramp by comparing with an accepted neighbor.

Select either seeded fill block to inspect its binary mask, area and bounds. Its parameters replace the sample's image click, tolerance sliders and connectivity toggle. The following image arithmetic block paints the selected pixels white.

With the saved settings, the fixed fill covers 1,092 pixels and the floating
fill covers all 6,630 pixels of the ramp.

Adapted from [OpenCV's floodfill.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/floodfill.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). Uses the original [synthetic segmentation fixture](../assets/README.md#segmentation-fixture).
