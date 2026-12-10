# Find contours and their hierarchy

Open [contour_tree.json](contour_tree.json) in OpenCVDataflowGUI.

Run once and compare **Canny edges** with **Contour hierarchy**. Inspect the Hierarchy output for contour IDs, parent IDs and nesting depth. The hierarchy view colors levels separately. Canny makes thin edge bands that can have inner and outer outlines, so a hierarchy node need not represent a separate physical part.

The upstream demo changes its thresholds with one slider. This graph starts at 100 and 200. Keep High at twice Low to reproduce that relationship.

Adapted from [OpenCV's findContours_demo.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ShapeDescriptors/find_contours/findContours_demo.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The [synthetic fixture](../assets/README.md) replaces the tutorial input.
