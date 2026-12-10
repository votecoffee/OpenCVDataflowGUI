# Standard and probabilistic Hough lines

Open [hough_line_transforms.json](hough_line_transforms.json) in OpenCVDataflowGUI.

Run once and follow both branches from the same Canny edge map. **Standard Hough peaks** reports rho in pixels and normal angle in degrees. Its overlay draws supported spans on the source grid. **Probabilistic segments** reports endpoints using a 50-pixel minimum length and a 10-pixel gap.

The upstream standard call uses a strict vote comparison at 150, represented here by the inclusive minimum of 151. Thick strokes can yield peaks on both edges. The fixture has horizontal, vertical and oblique strokes.

Adapted from [OpenCV's hough_lines.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ImgTrans/HoughLine/hough_lines.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). This project uses the [original synthetic fixture](../assets/README.md#hough-tutorial-fixtures).
