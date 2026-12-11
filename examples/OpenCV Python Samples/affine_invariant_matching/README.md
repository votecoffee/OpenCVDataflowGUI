# Match an oblique PCB with affine-sampled SIFT

Open [the project](affine_invariant_matching.json) and click **Run**. The
graph loads a PCB photograph and makes an oblique view from four corner
pairs. It compares ordinary SIFT with SIFT run on 28 simulated tilt and
rotation views of each image. Both branches use the same feature limit,
L2 descriptor matcher, nearest-neighbor ratio, and match-distance limit.

| Detector | Candidate matches | Unique correct pairs | Precision |
| --- | ---: | ---: | ---: |
| Single-view SIFT | 16 | 3 | 19% |
| Affine-sampled SIFT | 81 | 49 | 60% |

These are the results for the saved warp on OpenCV 5.0. The two scoring
blocks use the known corner mapping and count unique pairs within 3 px
of their projected position. In their **Overlay**, green lines mark
correct unique pairs, red lines mark other candidates, and cyan ticks
mark the expected positions in the oblique image.

**Fit affine SIFT matches with RANSAC** estimates a homography from the
affine-sampled matches. **Review RANSAC inliers** shows the pairs accepted
by that fit. The saved replay retained 67 of 81 candidates, with 0.56 px
RMS reprojection error across those fitted inliers. The independent
scoring blocks count unique pairs against the known warp, so their
counts answer a different question.

To change the viewing angle, edit **Target points** in **Set the
reference corner mapping**. The same transform drives image warping and
scoring. Keep the corners ordered top left, top right, bottom right,
bottom left, and keep the quadrilateral inside the 480 × 320 image.
Change **Max tilt** in both affine-sampled detectors to try a smaller or
larger sample schedule.

Adapted from [OpenCV's ASIFT sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/asift.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
This version uses the bundled [VisA PCB2 photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs)
(CC BY 4.0) and a generated view. Its graph viewers show sets of accepted
and rejected pairs. SIFT and brute-force matching are options in the
upstream sample.
