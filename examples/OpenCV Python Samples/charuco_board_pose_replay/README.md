# Replay ChArUco board detection and pose

Open [the project](charuco_board_pose_replay.json), click **Run all**, and
open the **Filmstrip**. Each filename is a ticket. Select a thumbnail
to see marker IDs, ChArUco corner IDs, and the estimated board axes.
The axes use red for X, green for Y, and blue for Z.

| Frame | Visible board corners | Pose RMS | Ticket |
| --- | ---: | ---: | --- |
| `view-01.png` | 19 | 0.218 px | Pass |
| `held_out_board.png` | 17 | 0.068 px | Pass |
| `blank.png` | 0 | Unavailable | Fail |
| `view-08.png` | 22 | 0.158 px | Pass |

The blank frame has no pose or axes. Its ticket reports too few corners.
The final frame shows that pose estimation resumes once the board is visible.

**Find markers and board corner IDs** uses a 7 × 5 square board,
30 mm squares, 22 mm markers, and dictionary **4x4_50**.
**Solve and check the board pose** uses fixed camera intrinsics and distortion
and checks the pose against the observed corners. Open **Report** for
board-to-camera rotation, translation in meters, and per-corner errors.
The display uses 60 mm axes. Change **Axis length** to scale them, or
set it to zero to hide them.

Adapted from [OpenCV's ChArUco detection sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/aruco_detect_board_charuco.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
This version replays two views from the bundled [ChArUco calibration set](<../../opencv tools/charuco_lens_calibration/README.md>),
plus the separate cropped view and camera profile from [ChArUco validation](<../../opencv tools/validate_charuco_calibration/README.md>).
The blank control is an original 640 × 480 grayscale frame. These assets
are distributed under the repository's MIT license.


[Fixture and profile hashes](SHA256SUMS)
