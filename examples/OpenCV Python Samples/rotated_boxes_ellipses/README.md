# Rotated rectangle and ellipse fit

Open [rotated_boxes_ellipses.json](rotated_boxes_ellipses.json) in OpenCVDataflowGUI.

Run once. **Rotated rectangle overlay** shows the minimum-area rectangle of the outer rotated ellipse contour. **Standard ellipse fit** reports its center, full axis lengths and angle in Fit. The two fitting blocks read the same zero-based collection item. Change both Item index values together to compare another contour with at least five distinct points.

The upstream script fits all eligible contours. The project saves the right-hand ellipse as the initial selection. It draws the rotated box and exposes the fitted ellipse as numeric results.

Adapted from [OpenCV's generalContours_demo2.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ShapeDescriptors/bounding_rotated_ellipses/generalContours_demo2.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The [synthetic fixture](../assets/README.md) replaces the tutorial input.
