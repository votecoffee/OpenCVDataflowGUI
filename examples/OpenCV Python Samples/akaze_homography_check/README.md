# AKAZE matches and a known homography

Open [akaze_homography_check.json](akaze_homography_check.json) in OpenCVDataflowGUI.

Run once. **AKAZE matches** compares the reference photograph with a projectively warped view of the same image. MLDB descriptors use Hamming distance and the tutorial's strict ratio limit of 0.8.

**Check against known warp** uses the same saved matrix that generated the second view, with a 2.5-pixel reprojection tolerance. Inspect its Metrics and side-by-side overlay. Its precision counts unique matches inside the common image support. The upstream sample reports the fraction of all matches below the error threshold. **Estimate homography** is a separate registration branch that fits a matrix from the matches.

With the saved inputs and OpenCV 5.0, the ratio test returned 447 candidate
pairs. Of these, 414 were within 2.5 pixels of the known projected location
before counting unique pairs.

Adapted from [OpenCV's AKAZE_match.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/features/akaze_matching/AKAZE_match.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). Uses the bundled [VisA PCB photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
