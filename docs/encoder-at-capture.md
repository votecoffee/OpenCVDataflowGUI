# Resolve encoder position at image capture time

Use **Encoder at capture time** (`calibration.encoder_at_capture_time`) to
associate a recorded image or depth frame with an encoder sample history.
For **Image file**, select a **Timestamp manifest** with these fields:

| Field | Value |
| --- | --- |
| `schema` | `image_capture_timestamps_v1` |
| `clock` | The clock that stamped the exposures |
| `frames` | Records with the image basename in `filename` and the integer exposure stamp in `timestamp_ns` |

Use unique basenames in the selected images and one stamp per image.
Replay validates the manifest before issuing the first frame. Its relative
path is anchored to the project folder. **Encoder at capture time** also
accepts recorded RGB-D stamps or data containing `clock` and `timestamp_ns`.

## Record encoder feedback

Supply this JSON object on **Track** or in **Path**:

| Field | Value |
| --- | --- |
| `model` | `encoder_track_v1` |
| `clock` | Encoder feedback clock label |
| `counter_modulus` | Counter rollover value, or zero for unwrapped counts |
| `samples` | 1–20,000 records with increasing integer `timestamp_ns` and integer `count` |

Keep each recording within one continuous counter epoch and split the log
at known counter resets. Set **Maximum count rate** to a conservative bound
for the encoder. A wrapped track needs samples close enough that the
counter cannot travel half its range between adjacent readings at that rate.
The tool rejects ambiguous rollover and excessive count changes.

The block uses an exact sample when available and otherwise interpolates
inside a valid bracket, rounding to the nearest whole count. Set **Maximum
gap ms** to the largest feedback gap you can accept. With separate image and
encoder clocks, connect the accepted conversion from
[Align clocks from paired triggers](clock-alignment.md).

## Wire the conveyor tracker

Send **Accepted capture** to both the detector and **Track conveyor parts**.
Connect **Encoder** to the tracker and use zero for the tracker's **Encoder
modulus** because the lookup already unwraps the count. Set **Pixels per
count** from the camera-to-belt scale and direction. The accepted capture
and count carry the same ticket. A missing timestamp or feedback bracket
withholds both outputs, so the tracker can resume from the last accepted
frame when feedback returns.

The [recorded conveyor example](../examples/applications/conveyor_tracking/recorded_encoder/README.md)
includes rollover, a missed detection, a feedback gap and an offscreen prediction.

## Project tracks at a later encoder reading

Connect **Tracks** from **Track conveyor parts** to **Project conveyor tracks**
(`sequence.project_conveyor_tracks`). Use an unwrapped encoder in the tracker
with **Encoder modulus** set to zero. Wire later readings from that same
continuous counter into **Encoder** on the projector. The tracker includes
the snapshot encoder count and the last observed count for each part. The
projector stores the most recent snapshot during a run and accepts a query
even when there is no new camera result in that cycle.

**Projection** contains camera-plane poses in the snapshot coordinate frame.
Each record is marked predicted and indicates whether its projected center is
inside the original image. The query ticket belongs to the projection output.
The report includes the source camera ticket and both encoder readings.
**Conveyor projection** plots these positions against the camera field.

Set **Maximum travel pixels** to bound both the query displacement from the
snapshot and each part's net displacement since it was last detected. Tracks
that are merely predicted by a subsequent camera update still use their
original observation for the distance limit. When the camera clock is
available in the payload, an older capture on the same clock cannot replace
the most recent snapshot. Use **Reset** before a counter reset or a change
of conveyor stream. The [projection replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#update-tracks-between-camera-frames)
demonstrates a camera gap, offscreen projection, and a track reaching its limit.

## Report arrivals at a downstream line

Feed **Projection** to **Conveyor inspection line**
(`sequence.conveyor_line_crossings`). Also connect the projector's **Report**
to **Projection report** to clear the pending bracket if a query yields no
qualified projection. Define the finite line with **Line start** and **Line
end** in camera-plane pixel coordinates. The directed cross product of the
line vector and the point offset defines the positive side. For a vertical
line drawn from top to bottom, a part moving right crosses from positive to
negative.

The line checks for confirmed positions on opposite sides of **Deadband
pixels**. It interpolates the intersection only inside the defined line
segment and within **Maximum bracket counts**. The crossing count is rounded
to the nearest whole encoder count. The event includes the bracket counts,
interpolation fraction, direction, point, and encoder and camera tickets.
This remains a prediction derived from the latest qualified camera tracks.

**Crossings** emits only when the current query has one or more new
crossings. The report and chart retain the most recent crossing batch for
review. Each track ID is counted once until **Reset**. A track missing
from a projection loses its pending crossing bracket. If the bounded history
fills, reset the block to start a new count. The
[downstream crossing replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#report-a-downstream-crossing)
shows this on one conveyor lane.
