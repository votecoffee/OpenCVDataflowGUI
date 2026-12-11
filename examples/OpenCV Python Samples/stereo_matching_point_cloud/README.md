# Stereo matching and a metric point cloud

Open [the project](stereo_matching_point_cloud.json) and click **Run**. It estimates StereoSGBM
disparity on a bundled left/right pair, then reconstructs a colored cloud and
metric depth map using the stereo Q matrix.

| Surface | Expected disparity | Expected depth |
| --- | ---: | ---: |
| Near plate | 16 px | 1.5 m |
| Far background | 8 px | 3 m |

The graph defines a known pinhole rig with a 240-pixel focal length and a
0.10-meter horizontal baseline. The input is already rendered on the
rectified grid. Running it through the rectification block supplies the Q
matrix and output grid used by disparity search and reprojection.

- In **Estimate SGBM disparity**, open **Preview**, **Valid mask** and
  **Search report**. The block derives the disparity range from the 1.2–3.6 m
  search limits. Unsupported matches stay masked.
- In **Reproject onto the metric camera grid**, inspect **Depth** and open
  **Cloud** in Flyaround. Colors come from the rectified left view. The
  preview render also shows the two surfaces from an oblique angle.
- Connect **Save PLY / PCD point cloud** to **Cloud** and choose a fresh
  `.ply` path to export the reconstructed points. The saved project runs
  without creating an output file.

The expected depths apply to visible interior regions. Pixels close to
occlusion edges and at the image border have limited matching support.

Adapted from [OpenCV's stereo matching sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/stereo_match.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). This project uses a synthetic pair with
known intrinsics and baseline in place of the sample images and estimated
focal length. The app's cloud viewer replaces the external PLY viewer.

## Fixture

The 320 × 216 BGR views are original synthetic images distributed under
the repository's MIT license. Two independently textured layers are displaced
by known horizontal shifts. The nearer layer occludes part of the far layer.

| Image | SHA-256 |
| --- | --- |
| [two_planes_left.png](assets/two_planes_left.png) | fe94dea6347208e6098f174d7e2bc77341c092c37f8c26bddb17003d170b4bb4 |
| [two_planes_right.png](assets/two_planes_right.png) | 213911f62c3f02bbbb49567bddb7bf88c4128cb77d8265417013002c68046cf3 |
