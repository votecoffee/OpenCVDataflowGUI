# Contour moments and centroids

Open [contour_moments.json](contour_moments.json) in OpenCVDataflowGUI.

Run once and inspect **Centroids and contour IDs**. Each cross marks a centroid derived from contour moments. In **Contour hierarchy → Results**, inspect Collection to read each item's area, perimeter, center_x and center_y. Those measurements correspond to M00, arcLength, M10/M00 and M01/M00 for the fixture's nondegenerate contours.

The upstream demo prints the measurements and paints colored center dots. This graph shows labeled crosses and keeps detailed values in Collection.

Adapted from [OpenCV's moments_demo.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ShapeDescriptors/moments/moments_demo.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The [synthetic fixture](../assets/README.md) replaces the tutorial input.
