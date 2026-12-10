# Gradient Hough circles

Open [hough_gradient_circles.json](hough_gradient_circles.json) in OpenCVDataflowGUI.

Run once and inspect **Hough circles**. Median blur with a 5-pixel kernel prepares the image. The accumulator has one bin per input pixel, the minimum center separation is rows divided by eight (30 pixels here), and the radius range is 1 to 30 pixels. The Canny and accumulator thresholds are 100 and 30.

Inspect Circles for the floating centers and radii, plus Votes for the accumulator evidence. The graph draws detected outlines over the smoothed image and reports three circles on the supplied fixture.

Adapted from [OpenCV's hough_circle.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ImgTrans/HoughCircle/hough_circle.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). This project uses the [original synthetic fixture](../assets/README.md#hough-tutorial-fixtures).
