# Background subtraction replay

Open [the project](background_subtraction_replay.json) and click **Run** to step through the
video, or **Run All** to replay all 42 frames. **Replay part arrival, dwell and
exit** shows the current source image and its zero-based frame index in
**Info**. The source tickets have the form `part_enters_stops_leaves.avi#000012`.

Both subtractors start with a clean model. After eight learning frames, each
publishes **Mask** (white pixels are foreground) and **Background** (the
learned scene). Run from the start and inspect the blocks at frames 11, 12 and
34. The empty scene produces black masks. The part first appears on frame
12 and enters the masks. Once it stops moving, both adaptive models eventually
learn its appearance as background. The part leaves on frame 35. MOG2 can show
its old footprint briefly while the model adapts to the empty scene again.

The fixed learning rate of 0.15 and disabled shadow detection make the change
visible in a short clip. Reopen the project to start a fresh replay after
reaching the end. See [Known-foreground background subtraction](../known_foreground_background_subtraction/README.md)
for the paired comparison.

Adapted from the [OpenCV background subtraction tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/video/background_subtraction/bg_sub.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). Both algorithms receive the same bundled
[synthetic video](../assets/README.md#background-subtraction-replay), replacing
the tutorial's external video input.
