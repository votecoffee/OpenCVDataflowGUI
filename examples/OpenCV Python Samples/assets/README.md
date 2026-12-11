# Synthetic tutorial fixtures

## Contour tutorial fixture

[contour_shapes.png](contour_shapes.png) is an original 320 × 240, 8-bit
grayscale fixture shared by the four shape projects. It has two disjoint
foreground objects, one of which has a notch and a circular hole. It
isolates edge and fitting behavior from texture and capture noise.

- Start with a black raster.
- Fill the notched polygon with intensity 240. Its ordered vertices are
  (32, 34), (164, 34), (164, 70), (115, 70), (115, 123), (164, 123),
  (164, 183), and (32, 183).
- Cut out a black circle at (70, 100) with radius 19.
- Draw a filled ellipse at (241, 122) with semi-axes (44, 26), a 29° rotation,
  and intensity 215.
- Use OpenCV's default LINE_8 rasterization. The saved graphs use a
  3 × 3 box blur and Canny thresholds of 100 and 200.

The original fixture is distributed under the repository's MIT license.

SHA-256 2f44b5902e0e802fb0c1712959171cc610060a4a22da29ecf72a89e34a2c7bbb

## Hough tutorial fixtures

Both fixtures are original 360 × 240, 8-bit grayscale PNGs with a background
of 18 and foreground of 235. They are distributed under the repository's
MIT license.

- [feature_lines.png](feature_lines.png) has three 3-pixel LINE_8 strokes
  running (26, 55) to (330, 55), (110, 37) to (110, 215), and (28, 195) to
  (320, 120).
- [feature_circles.png](feature_circles.png) has three filled, anti-aliased
  circles. Their center and radius triples are (65, 62, 17), (184, 154, 25),
  and (292, 79, 29).

| Asset | SHA-256 |
| --- | --- |
| feature_lines.png | daa70322579c66e47ea902e5e5f3476b9570d3d365ebb3729c5e850b712ac33b |
| feature_circles.png | e8b154a207ed8eae47ff78fb5c388ecb7d7d4db822f03038ce8a43901e7faba3 |

## Segmentation fixture

[segmentation_patches.png](segmentation_patches.png) is an original
240 × 160, 8-bit BGR PNG for the segmentation and morphology examples.
It is distributed under the repository's MIT license.

- At each background pixel, add the same value from the pattern
  (3x + 5y) modulo 7 minus 3 to each component of BGR (30, 45, 65).
- For columns 22 through 106 and rows 40 through 117, start with BGR
  (55, 104, 151) and add floor((x − 22) / 2) to each channel.
- Draw a solid disk centered at (173, 82) with radius 33 in BGR (55, 173, 80)
  using OpenCV's default LINE_8 rasterization.

SHA-256 376a5b269cc7a56c490ae5e9985a8a59b7bb09a85498bc310d74cd270dbf872d

## Background subtraction replay

[part_enters_stops_leaves.avi](part_enters_stops_leaves.avi) is an original synthetic 42-frame color
clip, 192 × 128 at 10 fps, encoded as lossless FFV1 in AVI. The background
is a fixed gray grid and guide marks. A 28 × 24 rectangle of BGR
(30, 45, 230) appears in frame 12, moves right 18 pixels per frame through
frame 15, stays through frame 34 and leaves at frame 35. Frame numbers are
zero-based. The asset is distributed under the repository's MIT license.

SHA-256 a0b7b61dea5ce25cbf489375261d65adc13f0e40818ebbb71d7aae7c0279426f
