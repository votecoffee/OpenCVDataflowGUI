# Trace Lucas–Kanade points through an occlusion

Open [lk_track_trails.json](lk_track_trails.json). Click **Run** to step
through the clip or **Run All** to replay it. The video block's **Info** gives
the zero-based frame index.

- **Seed every five frames** searches for new corners on frames 0, 5, 10, 15,
  and 20. Its result goes to the filmstrip when there are enough mature tracks.
- **Refill when tracks are scarce** searches when fewer than 20 points remain.
  Open its **Overlay** and **Status** to see when it recovers.
- On both branches, each green trail retains up to ten positions for the
  same track ID. New corners show as amber dots. **Tracks** reports the
  ordered path and the forward/backward error in local image pixels.

The marker disappears in frames 12 and 13 and returns on frame 14. Count-based
replenishment seeds on the return and emits mature tracks on frame 15. The
fixed-interval branch waits until frame 15 to seed and emits on frame 16.
The new tracks have new IDs and start their own trails.

The branches use Shi–Tomasi corners, a 15 × 15 tracking window, up to two
pyramid levels above the original image, and a one-pixel limit on the largest
absolute x/y round-trip error. Expose **Result graphics** to route the trail
objects to your own result image.

The [marker clip](assets/marker_occlusion.avi) and
[reference motion](assets/motion_truth.json) are original MIT-licensed test
data. The video is lossless FFV1 and requires no camera.
Adapted from [OpenCV's Lucas–Kanade tracker](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/lk_track.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
