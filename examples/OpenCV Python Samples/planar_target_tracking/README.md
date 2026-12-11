# Track two planar targets in a video

Open [the project](planar_target_tracking.json), click **Run all**, and
open the **Filmstrip**. Green outlines mark accepted target fits.
The **Matches** output on each locator reports the four corners,
homography, inlier count, and reprojection RMS in current-frame pixels.

| Zero-based frame | Expected result |
| --- | --- |
| 0–1 | Both taught targets are found as their viewing angles change. |
| 2 | Target A is partly covered. Both targets still produce outlines. |
| 3 | A leaves the scene. B remains. |
| 4 | A returns on the opposite side of the frame. B is absent. |
| 5 | An untaught plate appears. Neither locator publishes a pose. |
| 6–7 | Both targets return, with their left/right order swapped. |

The graph has one ORB-based texture model per target, taught from
[Target A](assets/target_a.png) and [Target B](assets/target_b.png).
Each locator uses Hamming descriptor matching, RANSAC, and a minimum of
12 inliers to fit a homography independently on every frame. Open
**Texture correspondences** on either locator to inspect its proposed
and accepted points separately from the combined outlines.

The bundled 560 × 328, eight-frame [lossless clip](assets/planar_targets.avi)
is an original synthetic fixture under the repository's MIT license.
The replay found all 12 expected target appearances and withheld poses
for all four absent-target cases. The largest accepted corner error
was 6.7 pixels against the [rendered ground truth](assets/expected_quadrilaterals.json).

Adapted from [OpenCV's multitarget plane tracker](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/plane_tracker.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
This project uses saved reference images and independent Hamming
matchers in place of live rectangle selection and a shared FLANN-LSH matcher.
