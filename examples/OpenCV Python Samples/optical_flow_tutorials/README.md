# Optical-flow tutorials

Both projects replay the same textured target. Click **Run** to step through
the clip or **Run All** to replay it. The first frame supplies the reference
for the next one. The video block's **Info** shows the current frame index.

The target moves **(+4, +2) pixels per frame** through frame 6 and
**(−3, +1) pixels per frame** from frame 7 onward. Positive x is right and
positive y is down.

## Sparse Lucas–Kanade

Open [the sparse project](sparse_lucas_kanade.json). The tracker detects Shi–Tomasi
corners and follows them with pyramidal Lucas–Kanade. It uses the tutorial's
corner settings and 15 × 15 tracking window, two pyramid levels above the
original image, and a forward/backward check with a one-pixel tolerance.

**Overlay** marks the current points. **Tracks** gives each accepted point's
ID, previous and current coordinates, displacement, age, and errors. Inspect
frames 6 and 7 to see the change in horizontal motion. The preview marks
current locations without accumulating tracks on the display.

Adapted from [OpenCV's sparse optical-flow tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/video/optical_flow/optical_flow.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The bundled motion clip replaces the
external traffic video.

## Dense Farneback

Open [the dense project](dense_farneback.json). Farneback uses the tutorial's native
solver settings. A second branch estimates the same motion with DIS, using
its Medium preset. Inspect **Visualization** on each branch. Hue indicates
direction and brightness indicates magnitude, with a fixed six-pixel scale
to make the two estimates and different frames comparable. **Flow** retains
the signed vectors in pixels. Compare the hue at frames 6 and 7.

Flow vectors are indexed on the previous frame and point to the current
frame. **Pull current pixels onto the previous grid** samples the current
image at those endpoints. **Coverage** marks valid donors after checking
forward/backward agreement within 0.75 pixels. Near the moving boundary
and in low-texture areas, inspect coverage and the estimates before using
them for measurement.

Adapted from [OpenCV's dense optical-flow tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/video/optical_flow/optical_flow_dense.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The fixed brightness scale replaces its
per-frame normalization.

## Fixture

[optical_flow_translation.avi](assets/optical_flow_translation.avi) is an original synthetic 13-frame
224 × 152 color clip at 10 fps, encoded as lossless FFV1 in AVI and
distributed under the repository's MIT license. Its underlying texture and
frame offsets are fixed, with a stationary horizontal line outside the part.

SHA-256 e0bc38a79490ba49cafa7d20b33a14795fd1df480f67ec46301a1c7d694613b8
