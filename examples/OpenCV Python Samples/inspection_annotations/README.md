# Draw fixture geometry and crop-aware callouts

## Draw fixture geometry

Open [fixture_geometry.json](fixture_geometry.json) and click **Run**. The
composition shows the part window, tilted bore limit, bore center, filled
keep-out polygon and fixture datum line. Select **Compose review image** to
see the output, or open the filmstrip result. Use **Choose graphics…** on the
compositor to hide individual layers. Select **Original fixture plate** to
review the raw image.

## Review a crop

Open [cropped_probe_callouts.json](cropped_probe_callouts.json) and click
**Run**. The review image shows a probe approach arrow, datum marker, label,
open path and filled sweep sector. The annotations use coordinates from the
full fixture image. The compositor moves them to the crop's pixel grid and
clips the open path at the crop edge. Try changing the crop origin to move
the viewing window while keeping the annotations on the same features.

## Use it in your own graph

Wire the reference image to **Add annotation layer**
(`cv.annotation_layer`). Choose a shape and set its coordinates in that
image's pixels. Use one layer per shape so reviewers can select each
independently. Wire the exposed **Result graphics** connector to one of
the graphics slots of **Overlay result graphics** (`cv.overlay_result_graphics`).
Give the compositor the original image or a derived image with matching
ticket and known coordinate lineage. Its image output can feed the filmstrip
or an image writer.

| Shape | Coordinates and settings |
| --- | --- |
| Line, arrow or rectangle | **Origin** and **End** set the endpoints or opposite corners. Set **Arrow tip fraction** for arrows. |
| Open polyline or closed polygon | Set **Vertices** to a list such as `[[28, 10], [53, 20], [48, 45]]`. A polygon closes automatically and can be filled. |
| Circle or ellipse | Set **Origin** to the center. Use the circle radius or both ellipse radii. Ellipse rotation and sweep are clockwise in image coordinates, in degrees. Use 360 for a complete ellipse. A filled partial sweep renders a sector. |
| Marker or label | Set **Origin** to the anchor. Marker size, label size and stroke width are in rendered pixels. Wire **Text** to supply a changing label. |

Wire **Points** to use coordinates from a measurement or other upstream
tool. Supply `[[x, y]]` for a center or anchor, two pairs for a line,
arrow or rectangle, or the full list of path vertices. Transform points
into the reference image's frame before wiring them. **Line type** offers
4-connected, 8-connected and antialiased rasterization for shapes.
OpenCV's antialiasing applies to 8-bit images.

The projects adapt the primitive drawing operations from
[OpenCV's basic geometric drawing tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/BasicGeometricDrawing/basic_geometric_drawing.py)
and [drawing.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/drawing.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The [fixture image](assets/fixture_plate.png) and graphs are original
MIT-licensed examples.
