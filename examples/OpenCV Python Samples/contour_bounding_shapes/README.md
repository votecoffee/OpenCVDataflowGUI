# Bounding rectangles and circles for contours

Open [the saved project](contour_bounding_shapes.json) and run once. The graph
converts the source to grayscale, applies a 3 × 3 box blur, runs Canny with
thresholds of 100 and 200, and traces the complete contour tree. The
[synthetic contour fixture](../assets/README.md) gives six contours, including
nested boundaries.

Open **Simplify and enclose all contours** in the Results tab. Green shows the
approximated polygons, gold shows their axis-aligned bounding rectangles, and
blue shows their minimum enclosing circles. The three collections share IDs.
Use the **Polygons**, **Boxes**, or **Circles** connector to filter, sort, or
draw that collection downstream.

The saved tolerance is three pixels. Both enclosures are measured on the
approximated polygons. Set the tolerance to zero to enclose the original
vertices. The drawing controls affect only the preview and graphics. Use an
input collection filter to restrict which contours are measured.

Recreated from the [OpenCV contour bounding shapes tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ShapeDescriptors/bounding_rects_circles/generalContours_demo1.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
