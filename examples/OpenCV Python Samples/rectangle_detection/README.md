# Find near-right-angle rectangles

Open [rectangle_detection.json](rectangle_detection.json) and click **Run all**.
The filmstrip shows outlines on the original image. Select the rectangle block
and inspect **Rectangles** for the ordered corners, area, corner-angle error,
and the channel and threshold that produced each fit.

| Image | Expected result |
| --- | --- |
| 01, color and rotation | Two rectangles. The colored rectangle on the left blends into its surroundings in grayscale. |
| 02, dark and tilted | Two rectangles, including a dark target and a rotated square. |
| 03, no rectangle | Zero rectangles. The skewed quadrilateral and circle are rejected. |

The default pass smooths each color channel, then finds contours on a dilated
Canny image and on several intensity thresholds. Convex four-corner fits
must meet the area and right-angle limits. **Duplicate IoU** merges repeated
fits based on polygon overlap. Use **Maximum side ratio** near 1 if you
need similarly sized edges. **Angle tolerance** is measured on the current
image grid, so rectify strongly perspective-distorted images first.

The [synthetic images and polygon truth](assets/shapes_truth.json) are MIT.
The graph found all four intended rectangles with at least 0.95 intersection
over union against the rendered polygons. Switching **Channel mode** to
**Grayscale** leaves only one of the two rectangles on the first image.

Adapted from [OpenCV's squares sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/squares.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
