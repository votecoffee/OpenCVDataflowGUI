# Resolve closely spaced circle centers

Open [hough_circle_spacing.json](hough_circle_spacing.json) and click **Run**.
Compare the left panel, with a 10-pixel minimum center distance, and the right
panel, with a 30-pixel minimum. Both branches use the same median-filtered
image, Canny threshold, accumulator cutoff, and radius bounds.

The [fixture](assets/fixture.png) has a pair of 10-pixel-radius marks whose
centers are 25 pixels apart, plus a larger isolated mark. The 10-pixel
minimum retains all three detections. The 30-pixel minimum retains the
isolated mark and one member of the pair. Inspect **Circles** and **Votes**
to see the fitted geometry and accumulator evidence.

The synthetic mark image and [known centers and radii](assets/truth.json)
are MIT. Adapted from [OpenCV's Hough circles snippet](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/houghcircles.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
