# Recover pose and sparse structure from two views

Open [the project](essential_matrix_reconstruction.json) and click **Run**.
Two SIFT blocks find features in the bundled camera views. FLANN pairs their
descriptors with a 0.75 nearest-neighbor ratio. The reconstruction block
estimates an essential matrix, recovers left-to-right camera motion, and
triangulates the matches that satisfy the depth, parallax, and reprojection
checks.

- Open **Review accepted and rejected pairs → Overlay**. Green marks
  accepted pairs and red marks rejected pairs. Use **Show → Outliers**
  to isolate the rejects. **Info** counts all matches, even when **Max pairs**
  limits the number of lines drawn.
- In **Recover pose and triangulate matches**, inspect **Report** for
  per-view pixel residuals and translation direction. Open **Cloud** in
  Flyaround or select **Look across the six depth planes** for an oblique
  preview. The cloud's source indices refer to the original match rows.
- The saved project uses **Baseline length = 0**. Translation has unit
  length, so cloud depth is in multiples of the unknown camera separation.
  Try **Baseline length = 0.22** with **Baseline units = m** to use this
  fixture's known separation. The six depth levels are 1.90, 2.20, 2.65,
  2.90, 3.30, and 3.65 m.

The bundled replay retained 313 of 351 matches with about 0.09 px RMS
reprojection error in each view. With the known baseline, the median depth
on each tile was within 7 mm of the rendered depth. Counts can vary with
OpenCV builds.

Adapted from [OpenCV's essential-matrix reconstruction sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/essential_mat_reconstr.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The project uses two synthetic pinhole views with the same focal length
and principal point, a wider depth range in baseline units, and a FLANN
KD-tree index. The match viewer and Flyaround replace the sample's native
display windows.

## Fixture

The 640 × 480 views are original synthetic images distributed under the
repository's MIT license. Six independent textured tiles occupy different
depths. The second view is projected from a translated and rotated camera.
Both cameras use 680 px focal lengths and a principal point at (320, 240).

| Image | SHA-256 |
| --- | --- |
| [depth_tiles_left.png](assets/depth_tiles_left.png) | cf1129e83b792d8e6449f042557a44611bb4124b377cdefd0c085289440de88d |
| [depth_tiles_right.png](assets/depth_tiles_right.png) | 55abee08059c28220ca38ecf5fb78bed0ddaf3bd99c5b08b2bb8188fcdb3f6d7 |
