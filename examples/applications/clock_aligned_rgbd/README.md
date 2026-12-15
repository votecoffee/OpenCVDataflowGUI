# Measure RGB-D captures across separate clocks

Open [clock_aligned_robot_frame.json](clock_aligned_robot_frame.json) and choose
**Run All**. The depth recording uses a camera clock with a different epoch
and rate from the clock on the robot feedback. **Align clocks from paired
triggers** fits the conversion from eight training events and checks three
held-out events. The expected rate difference is **+450 ppm**.

| Capture | Result |
| --- | --- |
| 1 and 2 | Look up the flange pose on the robot clock and measure the landmark near **[130, 200, 920] mm** in robot base. |
| 3 | Hold because the robot pose bracket is 60 ms and the limit is 25 ms. |
| 4 | Hold because the stamp is 0.5 seconds beyond the calibrated source-clock interval. |

Open **Clock alignment residuals** for the error per paired event. On
**Resolve flange pose**, the report keeps the original camera stamp, converted
robot-clock stamp, and final pose lookup stamp. The example uses zero
additional pipeline delay, so the converted stamp is also the lookup stamp.
For a held capture the graph emits neither a pose nor a geometry verdict.

The [trigger recording](assets/trigger_pairs.json) models the same events
measured by both clocks. The depth rasters come from the original synthetic
[moving robot-frame replay](../moving_robot_frame/README.md). Both are MIT
examples. [build_example.py](build_example.py) regenerates the entire case in a
fresh directory using `--output`. See the [clock alignment guide](../../../docs/clock-alignment.md)
for the trigger schema and lookup ordering.
