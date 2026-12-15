# Align separate camera and robot clocks

Use **Align clocks from paired triggers** (`calibration.align_clocks`) when
the camera and robot record timestamps on different clocks. Record the same
physical trigger event on each system and match by event identity before
building the pair list. Retain the original integer nanosecond stamps from
both clocks.

## Record and qualify the conversion

Provide the same JSON object on **Pairs** or in the optional project-relative
**Path**. See the [example trigger recording](../examples/applications/clock_aligned_rgbd/assets/trigger_pairs.json)
for a complete file.

| Field | Value |
| --- | --- |
| `schema` | `clock_trigger_pairs_v1` |
| `run_id` | Identifier of the matched trigger recording |
| `source_clock` | Clock label carried by the camera captures |
| `target_clock` | Clock label carried by the robot trajectory |
| `pairs` | 5–1024 records with `id`, `source_ns`, `target_ns`, and `role` |

Use unique event IDs and strictly increasing integer stamps on each clock.
Assign at least three events to `train` and two to `held_out`. Place the
held-out events within the training interval. The fitted model converts a
source stamp to the target clock using an integer reference stamp for each
clock and a rate adjustment in parts per trillion. Both clock epochs stay in
integer arithmetic. The block approves the conversion when the training span,
rate difference and maximum absolute residuals meet the configured limits.
The report identifies every event and its signed error after conversion.

## Use the alignment for a pose lookup

Connect **Alignment** to **Clock alignment** on **Pose at capture time** and
connect the recorded image or depth to **Capture**. The lookup checks both
clock labels and the inclusive training interval before converting. It
preserves the original image, ticket and capture timestamp. Select the lookup
report to see the source stamp, converted stamp and final pose query.

When a separate capture delay has been measured after clock conversion,
apply it with **Correction** or **Offset ms**. The lookup converts clocks first
and then adds the delay on the trajectory clock. Treat an offset fitted from
unconverted stamps as a separate calibration. Use the original capture stamp
for provenance and the final query timestamp for the robot pose.

Recalibrate after either counter resets or the clock rate changes. Keep
independent hardware trigger measurements for camera exposure and robot
feedback qualification. The [offline RGB-D example](../examples/applications/clock_aligned_rgbd/README.md)
includes a calibrated replay, an excessive robot bracket and a capture outside
the clock interval.
