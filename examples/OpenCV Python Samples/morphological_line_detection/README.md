# Extract horizontal and vertical lines with morphology

Open [the saved project](morphological_line_detection.json) and run once.
The synthetic ruled form has shaded paper, long rules, and short handwritten-style
strokes. After grayscale inversion and adaptive mean thresholding, two
morphological openings extract the long strokes by orientation.

- **Keep horizontal strokes** uses a 16 × 1 rectangle, the image width divided by 30.
- **Keep vertical strokes** uses a 1 × 12 rectangle, the image height divided by 30.
- **Apply blur only at edges** shows the vertical result in dark ink on white.
  It uses a 3-pixel adaptive threshold and 2 × 2 dilation to select edge pixels.
  The 2 × 2 box-filter values are written only inside that selection.

Open these blocks in **Results** to compare the masks and the smoothed
vertical image. The kernels are saved for the 480 × 360 fixture. Adjust
their lengths if you replace it with an image of a different size.

Recreated from the [OpenCV morphological line extraction sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/morph_lines_detection/morph_lines_detection.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The ruled form is an original generated fixture.
