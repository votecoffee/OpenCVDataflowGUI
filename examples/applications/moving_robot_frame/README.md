# Measure a moving RGB-D capture in robot coordinates

Open [moving_robot_frame.json](moving_robot_frame.json) and choose **Run All**.
**Pose at capture time** adds a known **+5 ms** correction to each depth
timestamp and interpolates the bracketed flange pose. The existing
[robot-frame measurement ToolBlock](../robot_frame_measurement/README.md)
then puts the center landmark in the robot base. The fixture moves along Z
at 2 mm/ms and has one stationary landmark at **[130, 200, 920] mm**.

| Capture | At +5 ms | At 0 ms |
| --- | --- | --- |
| 1 and 2 | Pass within 2 mm of the nominal base position. | Fail. Both measurements are 10 mm below nominal. |
| 3 | Hold. Its 60 ms pose bracket exceeds the 25 ms limit. | Hold for the same gap. |

To compare, set **Offset ms** on **Resolve flange pose** to 0 and rerun from
the start. Inspect its `report` for the capture and query timestamps, bracket
and status. **Measure in robot base** shows the reconstructed cloud and
distance for accepted timing. On the third ticket the timing block reports
`pose_bracket_too_wide` and emits neither the pose nor the accepted
capture. The measurement and the final geometry judgment stay inactive.

## Supply your own recording

Use **Calibration → Robot coordinates → Pose at capture time**. Connect a
recorded RGB-D image or depth packet. For another acquisition adapter,
provide a data object with `clock` and an integer `timestamp_ns`. The
recorded RGB-D path uses the stamp on the connected image plane, so wire depth
when measuring depth. The block preserves the capture ticket when available.

The saved **Trajectory** parameter or optional `trajectory` input takes a
`pose_track_v1` object. Set `clock`, `source_frame`, `target_frame` and
`units` (`m` or `mm`). Provide `samples` in increasing timestamp order.
Each sample has an integer `timestamp_ns` and a rigid 4×4
`source_to_target` matrix in those frames and units. The block interpolates
translation linearly and rotation with SLERP. It accepts an exact timestamp
directly, holds across oversized brackets, and withholds poses outside the
track or with mismatched clock labels. Wire `accepted_capture` and `pose`
together into downstream measurement.

The [calibrated timing replay](../hand_eye_timing/README.md) wires an approved
correction into this same measurement workflow.

The fixture uses a declared common acquisition clock and a supplied offset.
The synthetic replay verifies association and reconstruction. Physical
latency, exposure timing and accuracy require separate measurements.
`build_example.py` regenerates the project and the original synthetic
recording, which is covered by the project [MIT license](../../../LICENSE).
