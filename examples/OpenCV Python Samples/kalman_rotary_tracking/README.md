# Track a rotating marker with Kalman prediction

Open [kalman_rotary_tracking.json](kalman_rotary_tracking.json) and click
**Run All**. Double-click a filmstrip result to inspect it. The dim cross
marks the known angle and the bright dot is the measured marker. A threshold
and centroid measurement turn the marker into one observation per frame.

| Ray | What it shows |
| --- | --- |
| Red | Measured angle |
| Yellow | Prediction at the current frame before correction |
| Green | Filtered angle at the current frame |
| Cyan | Forecast for the next frame |

The angle crosses 0° early in the clip. Frames 18–20 hide the dot, so the
tracker predicts through the gap. Frame 24 supplies a bad observation and the
`Report` marks it as an outlier. **Pose** places a coordinate frame at the
pivot with the filtered orientation.

After warmup on this clip, measured RMS error was 4.8° and filtered
RMS error was 3.3° on the accepted observations. During the three hidden
frames, the largest prediction error was 2.02° against the known angle.

## Use it in an inspection

**Track rotary angle (Kalman)** (`sequence.track_rotary_angle`) accepts a
single centroid or a counterclockwise angle in degrees. Point the positive X
axis to the right in image coordinates. Set **Pivot** to the rotary center,
**Dt seconds** to the frame interval, and **Period** to 360 for a directed marker
or 180 for an axis. A wired **Dt** can provide the actual elapsed seconds.

Tune **Measurement sigma degrees** and **Acceleration sigma deg/s²** for the
measurement noise and changes in rotation rate. Set **Maximum innovation
degrees** to reject outliers and **Max missed** to bound prediction without a
correction. A null or empty observation counts as a miss. After that limit,
the block withholds the pose until it acquires and warms up again. The prior
motion chooses the branch at wraparound, so use a sampling rate that keeps
the rotation between updates unambiguous.

The [rotary clip](assets/rotating_marker.avi) and
[reference angles](assets/rotation_truth.json) are original MIT-licensed
fixtures. Adapted from [OpenCV's rotating-point Kalman sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/kalman.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
