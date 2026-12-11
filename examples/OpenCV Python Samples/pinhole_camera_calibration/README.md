# Fit and verify a pinhole camera calibration

These two projects fit camera intrinsics and lens distortion, measure
reprojection on a separate board view, and undistort that view with the
fitted profile.

| Project | Run | Fit views | Fit RMS | Held-out RMS |
| --- | --- | ---: | ---: | ---: |
| [Checkerboard](checkerboard_calibration.json) | **Run once** | 10 | 0.102 px | 0.055 px |
| [ChArUco](charuco_calibration.json) | **Run all** | 7 | 0.139 px | 0.166 px |

1. Open **Fit camera intrinsics and distortion → Fit report** for the
   per-view errors and board-to-camera poses. Both examples fit two radial coefficients and tangential distortion. They
   hold the third radial coefficient at zero using **Fix k3**.
2. Open **Measure held-out reprojection error → Report** and
   **Show held-out corners and residuals**. The checkerboard has all 54
   inner corners. The held-out ChArUco view contributes 22 detected
   corner IDs. The residual drawing magnifies the errors for display.
3. Compare **Open the held-out board image** with **Undistort the held-out
   image**. Connect **Save image** to the corrected output and set a file
   path to export a copy. The saved examples run without writing output
   files.

The checkerboard fitter reads its configured calibration image paths in a
single run. Set the inner-corner count and square spacing for your board.
The ChArUco workflow builds an observation from each image, then fits
after seven have arrived. Keep its batch size aligned with the image list.
The held-out image is separate from the training paths in both projects.

## Inputs and verification

- The 640 × 480 checkerboard images are original synthetic renders
  distributed under the repository's MIT license. The board has 9 × 6
  inner corners at 25 mm spacing. The simulated camera has
  `(fx, fy, cx, cy) = (620, 605, 318, 243)` in pixels and
  `(k1, k2, p1, p2, k3) = (-0.29, 0.085, 0.0015, -0.002, 0)`.
  The holdout was rendered at a separate pose. Compared with the ideal
  pinhole projection, its detected corners moved from **7.52 px RMS**
  error before correction to **0.24 px RMS** after correction.
  [Fixture hashes](assets/SHA256SUMS)
- The ChArUco project uses the existing rendered [ChArUco lens
  calibration views](<../../opencv tools/charuco_lens_calibration/README.md>).
  It fits views 01 through 07 and reserves view 08 for validation and
  correction. Both project replays used OpenCV 5.0.

Adapted from [OpenCV's camera calibration sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/calibrate.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The graph uses bundled rendered targets and in-app views for the fit,
residuals, and corrected image.
