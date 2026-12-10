# Signed contour distance and a sampled inscribed circle

Open [the saved project](contour_signed_distance.json) and run once.
**Find outer and inner contours** detects the two boundaries of the synthetic
hexagon outline. **Distance to outer contour** measures each pixel center
against contour item 0, the outer boundary.

Open the **Results** tab for a red interior, white boundary, and blue exterior.
The circle is a separate result graphic centered on the deepest sampled point.
On this 400 × 400 fixture its center is (195, 210) and its radius is 78 pixels.
The result estimates the largest inscribed circle on the pixel grid. It uses
the selected outline as a single closed ring.

Use the `distance` connector for the signed float32 map and `measurements`
for the extrema, location, and circle. A mask or region limits the centers
measured, leaving NaN at unmeasured pixels. Distances still measure to the
original outline. With no selected interior pixels, there is no circle.

The example reproduces OpenCV's [point-polygon test sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ShapeDescriptors/point_polygon_test/pointPolygonTest_demo.py)
and its synthetic hexagon. The tutorial is [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
