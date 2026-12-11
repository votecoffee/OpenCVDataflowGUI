# MeanShift and CamShift color tracking

The two projects replay the same moving orange target as it grows and rotates.
Click **Run** to step through frame by frame or **Run All** to replay the
clip. Frame 0 teaches the hue histogram. Tracking begins at frame 1.
**Info** on the video block identifies the current frame.

## Compare MeanShift and CamShift

Open [the comparison project](compare_mean_shift_cam_shift.json). Both tracker blocks teach from
the same initial rectangle, use 180 hue bins, exclude low-saturation pixels
and keep the taught histogram fixed. Each processes the same ticketed frame
with independent state.

Open each tracker's **Results** tab at the end of the run. MeanShift keeps
its original 46 × 27 pixel window and follows the color mass within it.
CamShift adjusts scale and rotation. At frame 23, its **Geometry** reports
a center near (138, 75) and an equivalent ellipse roughly 61 × 29 pixels.
The CamShift orientation describes an axis with a 180° ambiguity.

Adapted from the OpenCV
[MeanShift tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/video/meanshift/meanshift.py) and
[CamShift tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/video/meanshift/camshift.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The local replay replaces their external
traffic video.

## Teach a CamShift target

Open [the editable teaching project](teach_cam_shift.json). The **Editable teaching
region** block supplies the seed rectangle. Its **Overlay** shows the
selection after the first run. The CamShift block reads the seed when it
builds its 16-bin hue histogram. Later outputs include:

- **Probability** for the backprojected hue histogram. The orange target is
  bright and the low-saturation comparison patch is dark.
- **Histogram** for the taught bins and the training ticket.
- **Geometry** for the current center, axes and angle.

To try a different seed, run once from a freshly opened project. Select
the teaching block and use **Draw / edit region…** on that first frame.
Select the tracker and click **Reset sequence memory**, then click **Run All**
to rewind the video and teach the new seed. A seed covering only gray
background has too few eligible pixels to teach.

Adapted from [OpenCV's interactive CamShift sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/camshift.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The graph's region editor and Results tab
replace the sample's mouse-selection and backprojection windows. The video
replaces its live capture.

## Fixture

[color_track_rotation.avi](assets/color_track_rotation.avi) is an original synthetic 24-frame
224 × 144 BGR clip at 10 fps, encoded as FFV1 in AVI and distributed
under this repository's MIT license. Its orange ellipse moves right by four
pixels per frame, grows, and rotates by three degrees per frame. The rail
and two comparison patches are stationary.

SHA-256 b32a0f5daad11f186af0a6df7eef30b52b155afd3755fea1eba114f2c06f1b97
