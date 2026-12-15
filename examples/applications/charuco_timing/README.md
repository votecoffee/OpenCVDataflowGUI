# ChArUco images to hand–eye timing

Open [charuco_timing.json](charuco_timing.json) and choose **Run All**. The graph
detects the board in 24 generated camera images, refines the corner coordinates,
and estimates a board-to-camera pose for each frame. It then estimates a camera
clock correction from the poses and the saved robot feedback.

1. Select **Detect ChArUco board** to inspect corner marks on a captured image.
   The board has 7 × 5 squares with 30 mm sides and 22 mm markers.
2. Select **3D object pose (PnP)** to see the final pose and its reprojection RMS.
   Each accepted pose enters the batch with the image's filename ticket.
3. Select **Assemble timed hand–eye observations** after the last frame. The
   report should show 24 matched capture IDs. The block pairs IDs with the
   original integer nanosecond timestamps in [the manifest](assets/motion_manifest.json).
4. Open **Calibrate hand–eye timing from motion** and select **Timing search**.
   The fit should recover approximately **+35 ms**, which is added to camera
   header time when looking up the robot pose. Eighteen captures train the fit.
   Six separate captures check its closure against 2 mm and 0.4° gates.

The reference replay recovered +34.980 ms with 0.354 mm translation RMS
and 0.036° rotation RMS on the six held-out views.

For a missing-board control, copy the whole case folder and replace one PNG
with a blank 800 × 600 image of the same name. Reopen the copied project and
choose **Run All**. Detection fails on that frame, the pose batch stays at
23 of 24, and the graph issues no correction. Reopen the project to start a
fresh replay. Keep the manifest, robot track and image tickets from the same
recording when adapting the example.

The images and trajectory are original synthetic controls published under
the repository's MIT license. [build_example.py](build_example.py) regenerates
them in a new directory with `--output`. The manifest contains robot feedback
and image timestamps. The target poses are measured when the graph runs.
For the input contract and physical validation procedure, see the
[hand–eye timing guide](../../../docs/hand-eye-motion-timing.md).
