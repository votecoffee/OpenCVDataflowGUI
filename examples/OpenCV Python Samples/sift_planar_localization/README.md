# Locate a PCB panel with SIFT and FLANN

These four projects use the same reference panel and cluttered scene. Open a
project and click **Run**. The scene uses real PCB photo crops on a synthetic
background, with a known perspective transform and a simulated occluder.
The bundled OpenCV wheel supports SIFT. The original tutorials use SURF,
which requires an OpenCV build with the nonfree option enabled.

## Detect keypoints

Open [detect_keypoints.json](detect_keypoints.json). **Overlay** shows keypoint
scale and orientation on the panel. **Features** contains each point and its
128-value float descriptor. Adjust **Contrast threshold** to see how weak
features are rejected. [Original detection tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/features/feature_detection/SURF_detection_Demo.py)

## Match with brute force

Open [match_brute_force.json](match_brute_force.json). **Nearest** returns one
best L2 match per query descriptor within the distance limit. Several query
descriptors can select the same scene descriptor. **Review matches against the
known warp** uses the scene's independently saved transform to color correct
and incorrect correspondences and report precision. [Original descriptor tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/features/feature_description/SURF_matching_Demo.py)

## Filter with FLANN

Open [match_flann_ratio.json](match_flann_ratio.json). A candidate survives
when its distance is below 0.70 times the runner-up's distance. Compare the
match count and **Metrics** with the brute-force project on the same images.
On the bundled scene, brute force produced 700 matches at 61.2% measured
precision. FLANN retained 338 matches at 94.7% precision.
[Original FLANN tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/features/feature_flann_matcher/SURF_FLANN_matching_Demo.py)

## Locate the panel

Open [locate_panel.json](locate_panel.json). FLANN candidates pass to RANSAC
with a 2.5-pixel reprojection threshold. **Inspect projected corners** reports
the four reference corners in scene pixels. **Locate the panel in the scene**
shows the projected rectangle as a mask and overlay. **Check the visible panel
footprint** accepts 58,000–70,000 pixels at the example's fixed imaging scale.
The supplied positive scene gives a 64,122-pixel footprint and a maximum
corner error of 0.16 pixels against the known warp.

To try the negative, open **Cluttered scene** and change its path to
`assets/scene_without_panel.png`. The partial PCB on the left can support a
homography. Its footprint is too small to pass the final area check. The
projected overlay and its 49,950-pixel footprint stay available for review.
[Original homography tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/features/feature_homography/SURF_FLANN_matching_homography_Demo.py)

## Sources

The tutorials are available under [OpenCV's Apache-2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The PCB photographs come from VisA PCB2 normal captures 0621 and 0000 by Yang
Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer,
*SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and
Segmentation*, ECCV 2022. The PNGs here crop, rotate, projectively warp or
composite those photographs. The derivatives retain CC BY 4.0.
[VisA publisher and license](https://registry.opendata.aws/visa/) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

[Scene reference](assets/scene_reference.json) lists input hashes, crops, output
hashes and the known transform. The prepared photo provenance is in
[Showcase sources](../../assets/showcase/SOURCES.md#visa-pcb-photographs).
