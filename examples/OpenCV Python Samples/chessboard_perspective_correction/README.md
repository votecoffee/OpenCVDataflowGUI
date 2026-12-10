# Chessboard perspective correction

Open [the saved project](chessboard_perspective_correction.json) and run it once.
**Generate oblique view** applies a known perspective warp to a synthetic
chessboard. **Restore frontal view** estimates the reverse mapping from the
detected corners and resamples the oblique image onto the reference's pixel grid.

1. Open the two **Find corners** blocks' Results tabs to see the 9 × 6 inner
   corner grids. Both use classic chessboard detection with subpixel refinement.
2. **Pair common grid corners** pairs the lists by index. The same physical corner
   must come first in both lists. With your own images, check the grid overlays
   and use **Reverse order** on one detector if its grid starts at the opposite corner.
3. **Fit oblique to reference** runs the direct homography fit. Inspect
   `rms_pixels` in the transform record for the reprojection error on the input pairs.
4. Open **Review 54 correspondences** to inspect the green pair lines side by side.
   Compare the restored image with **Frontal reference**. Some blur is expected
   after two resampling steps.

The example assumes a flat board visible in both images. With a different
reference size, update the restore block's width and height to match it.
The bundled scene exercises perspective correction without a camera.

Adapted from OpenCV's [perspective correction tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/features/Homography/perspective_correction.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The synthetic fixture comes from the repository's
[chessboard quality example](<../../opencv tools/chessboard_quality/README.md>).
