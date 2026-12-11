# Measure a broken grid with Hough lines

Open [hough_broken_grid.json](hough_broken_grid.json) and click **Run**.
The left view shows the standard Hough supports and the right view shows
probabilistic segments. **Polar lines** gives distance, normal angle, and
vote count. **Segments** gives the actual endpoint pairs.

Both branches take the same Canny edge map. The standard branch uses an
inclusive vote minimum of 201, equivalent to the tutorial's native
threshold of 200. The probabilistic branch uses 100 votes, a 100-pixel
minimum length and a 10-pixel maximum gap.

Look at the two lower horizontal traces in the [synthetic fixture](assets/fixture.png).
The probabilistic transform bridges the short break at y = 296 and returns
separate segments around the longer break at y = 246. The standard view draws
the span between the extreme supporting points. Each thin trace can yield
two detections because Canny sees the two intensity transitions.

To try the shorter-segment snippet settings, set **Canny high** to 200,
**Standard minimum votes** to 51, **Probabilistic votes** to 40, and
**Minimum length** to 50. The fixture and its [line coordinates](assets/truth.json) are MIT.

Adapted from OpenCV's [standard tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/hough_line_transform/hough_line_transform.py),
[probabilistic tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/hough_line_transform/probabilistic_hough_line_transform.py),
and [Hough lines snippet](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/houghlines.py) under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
