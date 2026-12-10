# Contour tutorial fixture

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
