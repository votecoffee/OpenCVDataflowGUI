# Outline stable intensity regions in a moving label

Open [mser_video_replay.json](mser_video_replay.json) and click **Run all**.
Double-click a filmstrip result to inspect the green convex hulls. **Mask**
shows the union of the detected pixels. **Regions** lists the area, bounds
and center of each candidate.

The clip alternates between an empty belt and two moving label panels.
One panel has dark lettering and the other has bright lettering. The
detector finds stable pixel groups as the intensity threshold changes.
The area limits exclude small specks and whole panels.

| Zero-based frames | Expected result |
| --- | --- |
| 0, 5 and 8 | No detected regions. |
| 1–4 and 6–7 | Regions on all four glyphs. OpenCV 5.0.0 returns eight candidates on each of these frames. |

Several regions can overlap a single glyph. This example measures regions
for inspection or as input to a text-recognition pipeline. Change **Outline**
to **Box** and replay to compare
bounding rectangles with convex hulls. Both show the same detected regions.

The [lossless FFV1 clip](assets/moving_labels.avi) and its
[synthetic glyph locations](assets/glyph_truth.json) are covered by this
repository's MIT license. This example uses a finite clip in place of the
upstream sample's live camera. [OpenCV MSER video sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/mser.py) · [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)
