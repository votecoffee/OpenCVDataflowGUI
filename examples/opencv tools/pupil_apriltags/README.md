# Calibrated AprilTag detection

Install the optional backend with `python -m pip install ".[apriltags]"`.
On Windows Python 3.14, pip builds the pinned release from source using
Visual Studio 2022 Build Tools with C++ support. The extra also installs
the pthreads runtime for Windows. The verified installation uses the
Microsoft Visual C++ 2010 runtime required by that pthreads DLL.

Open [pupil_apriltags.json](pupil_apriltags.json) and run. The graph
detects **tag36h11 IDs 7 and 19** and uses the synthetic camera intrinsics
to measure their poses. The two tag centers have depths of about
**0.62 m** and **0.84 m**. Open **Poses** for the transforms and the
filmstrip for their outlines, IDs, and projected axes.

**Tags** preserves the native corner order, center, homography, Hamming
distance, and decision margin. **Poses** is measured by the shared
IPPE-square solver in tag-to-camera coordinates. The tag has +X right, +Y
down, and +Z into its printed face. Set **Tag size** to the measured side
between the black and white boundary corners. The single **Pose** output
is available when the block passes with exactly one qualified pose.

Ambiguous planar estimates remain visible under the tag's pose hypotheses.
The decoder can also run with just an image and emit 2D tags. A mask or
region keeps tags whose detected centers fall inside it.

The scene is original and MIT-licensed. [build_example.py](build_example.py)
regenerates it and its [known poses](truth.json) in a fresh destination.

[AprilTag coordinate and size conventions](https://github.com/AprilRobotics/apriltag#pose-estimation)
