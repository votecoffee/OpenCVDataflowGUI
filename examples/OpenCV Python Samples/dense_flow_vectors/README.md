# See dense flow across a shearing target

Open [dense_flow_vectors.json](dense_flow_vectors.json) and click **Run All**.
Double-click a filmstrip result to enlarge the comparison. The first frame
provides a reference and the four-panel comparison starts on frame 1.

| | Left | Right |
| --- | --- | --- |
| Top | Current source frame | Supported motion vectors on the source raster |
| Bottom | Farneback HSV motion view | Current pixels aligned onto the previous grid |

The bottom of the target moves farther per frame than the top. Compare the
arrows on frames 3, 4, and 5 to see the rightward motion, pause, and reversal.
The same forward/backward consistency mask gates the arrows and alignment.
The arrows are magnified four times for display and the underlying flow
remains in pixels. HSV hue gives direction and brightness gives magnitude.

On the bundled clip, the 95th-percentile interior flow error stayed below
0.07 pixels. Alignment reduced mean absolute pixel difference by at least
91% on the moving frames, and the paused frame emitted zero arrows.

**Draw dense flow vectors** (`cv.draw_flow`) accepts a dense field on the
image grid. Adjust **Step**, **Scale**, **Minimum motion** and **Color mode**
to make local changes easier to see. A mask or region filters the vector
origins. Expose **Result graphics** to route the arrow or line objects to a
separate overlay step. **Overlay** is an 8-bit color preview.

The [lossless clip](assets/shearing_target.avi) and
[known row-by-row motion](assets/motion_truth.json) are original MIT-licensed
fixtures. This graph adapts [OpenCV's Farneback snippet](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/opt_flow.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The remap panel shows
one alignment per pair so you can compare it with the previous captured frame.
