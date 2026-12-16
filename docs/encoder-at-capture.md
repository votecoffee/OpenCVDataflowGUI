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

## Teach pixels per encoder count

Use **Teach conveyor motion** (`calibration.teach_conveyor_motion`) to fit a
signed image displacement from observed target centers. Record unwrapped
encoder counts at exposure time. Keep each target in a fixed position on the
belt during its pass and use different passes to cover the camera areas
where the tracker will run.

| Field | Value |
| --- | --- |
| `schema` | `conveyor_motion_observations_v1` |
| `run_id` | Unique teaching run identifier |
| `image_size` | `[width, height]` of the teaching grid |
| `spatial` | Optional exact spatial payload for the taught image grid |
| `observations` | Rows with unique `id`, `pass_id`, integer `encoder_count`, `center: [x,y]`, and `role` |

Every pass needs at least three `train` observations and one `held_out`
observation within its training encoder interval. The fit gives each pass
its own origin and shares one translation vector across passes. It checks
the fitted travel in every pass and the pixel error of each observation.
The report includes the vector, travel and the original and predicted centers.

Connect **Motion** to **Motion calibration** on **Track conveyor parts**, and
select encoder motion. A wired calibration supplies the vector. The tracker
checks the image size and the exact spatial grid when supplied. A different
calibration starts a fresh tracking context. A withheld calibration keeps the
tracker inactive. Use a separate teaching record for a differently cropped
or rectified view. See the [two-pass example and slip control](../examples/applications/conveyor_tracking/recorded_encoder/README.md#teach-the-belt-motion).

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
An opposite-side sample inside the deadband can appear in **Report** as
`crossing_waiting_in_deadband`. That diagnostic records the signed pixel
distances, encoder query, capture ticket, and configured threshold. The
[deadband replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#see-where-the-crossing-estimate-waited)
shows how this wait can make an otherwise accurate crossing estimate arrive
after its window has closed.
The line uses the pixels-per-count vector from **Project conveyor tracks** to
rewind the current projection to the earlier encoder count. The rewound point
must still bracket the line with the later point. A new detection can move the
estimated center across the line while both points on its encoder trajectory
are already downstream. The line reports `encoder_motion_does_not_bracket` in
that case. A crossing that passes uses the rewound point for interpolation and
records `encoder_motion` in `bracket_basis`. Projection packets without a motion
vector use the two sampled projections and report `projected_samples`.

**Maximum estimate shift counts** is an optional agreement limit. Set a
positive value to require both motion estimates to cross the finite line in
the same bracket and within that many counts of each other. With the default
of zero, the latest qualified estimate still emits. When both trajectories
intersect within the bracket, `estimate_agreement` records their offsets from
`encoder_before` and the signed shift, calculated as the current offset minus
the earlier one. The comparison retains fractional counts before rounding the
emitted arrival count.

This remains a prediction derived from the latest qualified camera tracks.

**Crossings** emits only when the current query has one or more new
crossings. The report and chart retain the most recent crossing batch for
review. Each track ID is counted once until **Reset**. A track missing
from a projection loses its pending crossing bracket. **Report** shows deferred
and discarded brackets on the current query, with the track ID, known camera
and query tickets, and a reason. A wide bracket includes its actual and allowed
encoder span. An
intersection beyond the segment includes its pixel coordinates. If the bounded
history fills, reset the block to start a new count. The
[downstream crossing replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#report-a-downstream-crossing)
shows this on one conveyor lane.

## Map arrivals into belt coordinates

Connect **Crossings** to **Map conveyor crossings**
(`calibration.map_conveyor_crossings`) and connect the belt's planar calibration
to **Mapping**. Use the calibration for the same camera raster and workplane as
the tracked points. **Same frame** requires matching spatial metadata.
**Fixed grid** is an explicit choice for a saved calibration tied to an unchanged
camera, crop, and rectification. Set **Plane frame** to the physical frame name
and set **Maximum RMS** in the mapping's units.

By default the qualified area is the source raster, from [0, 0] through
[width − 1, height − 1]. Set **Qualified bounds** to
`[left, top, right, bottom]` only for a rectangle whose conversion has been
independently checked. Fit RMS alone does not establish accuracy beyond measured
support. The block holds a batch if its area crosses the calibration horizon.
For an oblique belt view, qualify the track projection in the same camera
geometry or first rectify to a belt view.

**Mapped** carries the original crossing records plus `point_physical`, with
the plane frame and units on the batch. Each record retains its pixel point,
encoder bracket and camera/query tickets. **Report** lists withheld events and
their reasons. When every event is withheld, only **Report** emits. The
[belt-coordinate replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#map-a-crossing-to-the-belt-plane)
includes an offscreen control.

## Verify predicted arrivals against recorded measurements

Connect **Crossings** from one **Conveyor inspection line** to
**Verify conveyor crossings** (`inspection.verify_conveyor_crossings`). Supply
the independently recorded witness as project-relative JSON or on **Witnesses**.
Latch the count in the same unwrapped encoder domain and at the same physical
part datum used by the prediction. Compensate any known sensor edge offset
before recording the reference count.

| Field | Meaning |
| --- | --- |
| `schema` | `conveyor_crossing_witness_v1` |
| `run_id` | Identifier of the witness recording |
| `spatial` | Exact crossing camera frame, including the root and raster transform |
| `line` | Directed inspection segment `[[start_x, start_y], [end_x, end_y]]` |
| `witnesses` | One labeled reading per paired camera capture |
| `witnesses[].id` | Unique ID of the downstream reading |
| `witnesses[].capture` | `source`, `kind`, and `value` of the crossing's later source camera ticket |
| `witnesses[].encoder_count` | Independently measured whole count |
| `witnesses[].direction` | `positive_to_negative` or `negative_to_positive` |

Pair the capture and downstream reading using independent labels. Use a file
source with filename tickets or an externally assigned ticket. The checker pairs
by source, kind, and value across replays. It refuses ambiguous pairings and
repeated use of a witness in the same run. **Report** records signed error as
witnessed minus predicted counts.
**Verified** emits only when every event in the batch passes. Review restarts
with a new run. This check starts when a prediction emits, so a full
qualification must also account for witness events with no prediction.

The [saved witness replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#check-the-arrival-against-a-downstream-witness)
shows both a matching reading and a late reading.

## Audit the complete replay

Save a detailed replay receipt and reconcile it with the same witness file
that the project used. Here `witness` is the top-level verifier block ID in
the example. Audit a top-level inspection line connected directly to the
verifier. Use `--line <id>` if the project has multiple lines. Use top-level
capture sources whose filename or external ticket names match the witness records.

```text
opencv-dataflow-api run conveyor_verified_crossing_replay.json --all-images --report conveyor-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses conveyor-run.json --witnesses assets/downstream_witness_nominal.json --block witness
```

The audit reads files only. It counts fresh camera and verifier emissions and
checks that each line emission has a matching verifier row and uses the witness
file digest to confirm which labels the verifier read. It can verify a
recorded arrival, report a prediction held by the block, flag duplicate
pairings, or identify a witness that had no prediction. A completed run with
the camera capture present and no matching prediction reports
`missed_prediction`. A missing camera capture reports `capture_not_replayed`.
Unresolved rows remain unresolved on incomplete or failed replays. The audit
counts fresh line diagnostics by reason and links records whose later camera
ticket exactly matches the witness. Several tracks may share that capture, so
the attached records give context for the miss.

The `timing` summary uses uniquely paired arrivals with matching direction,
including readings outside the configured count tolerance. It reports signed
mean and median error, mean absolute and RMS error, sample standard deviation,
and the witness IDs with the largest absolute error. Missing or ambiguous
pairs count toward unmeasured witnesses. The standard deviation is null with
fewer than two usable measurements. Use the replay-complete flag and witness
coverage to judge how much evidence the summary represents.

A completed audit exits 0 when all witnesses verify and every prediction pairs
with a witness. It exits 1 when the report contains a discrepancy or incomplete
evidence. A mismatched witness file or invalid receipt exits 2. The replay
command itself can report a graph failure even when it writes a complete
receipt, such as the encoder feedback gap in this example.

## Qualify a whole-count correction

Use `qualify-conveyor-offset` with saved JSON audits from different recordings
and a chosen maximum residual in whole counts. Use independent paired
captures from the same camera geometry and directed inspection line, with
the same belt direction, encoder count scale, and arrival datum. The evidence
applies to the recorded speed range and acquisition setup.

The fit uses the median of signed witness-minus-prediction errors rounded to
the nearest whole count. The audit checks that same offset on the held-out
pairs and reports the original error and corrected residual for each witness.
Timing-only failures in the raw audit still supply measured pairs. Both
recordings require complete, unambiguous evidence and at least two pairs by
default. Their run IDs, witness digests, and capture identities must be
distinct. Increase the pair minimum with `--minimum-pairs` for a larger study.

An approved offset is a value to review alongside the two recordings.
Qualification reads audit files and does not edit a graph. The
[two-recording example](../examples/applications/conveyor_tracking/recorded_encoder/README.md#qualify-an-offset-on-a-separate-recording)
includes a stricter residual limit that withholds approval.

## Apply the qualified offset in a graph

Connect **Crossings** from **Conveyor inspection line** to **Apply conveyor
offset** (`calibration.apply_conveyor_offset`). Set **Path** to the passing
qualification JSON or connect the report to **Qualification**. The block
checks the directed line, camera frame, acquisition source, and crossing
direction against the qualification.

**Arrivals** contains `conveyor_arrivals_v1` records with the original
`crossing_encoder_count`, the adjusted `arrival_encoder_count`, and the
source and query tickets. The report provides the fit and holdout provenance
and lists the original and corrected counts for each track. It records a hold
if the qualification or crossing context fails the checks. Use the qualified
encoder scale, speed range, and acquisition setup when applying the offset.

See the [graph replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#apply-the-qualified-offset-in-a-graph).


To verify corrected arrivals, connect **Arrivals** to a second **Verify
conveyor crossings** block and give it the same witness recording. The
report uses the corrected arrival count for its verdict and records the
original error beside the corrected error. For the completed CLI receipt,
select that verifier with `--block` and its offset producer with `--offset`.
The audit checks that original crossing, corrected arrival, and verification
rows match in each cycle. `timing` describes the corrected errors.
`uncorrected_timing` uses the same matched witnesses and original counts.
Use the original verifier's audit when fitting an offset.


### Check an offset on a third recording

Add `--qualification <qualification.json>` to the corrected witness audit
to check the frozen offset with new evidence. Use the same file that fed
**Apply conveyor offset**. The audit matches the applied qualification's
digest and counts, checks its line, camera frame, source and direction, and
rejects a witness recording that shares a run ID, recording digest, or capture
identity with the fit or holdout evidence.

The audit reports overlapping witness IDs in `independence`. A replay of the
original holdout is still available for before-and-after comparison without
this option. The
[third-recording example](../examples/applications/conveyor_tracking/recorded_encoder/README.md#check-the-offset-on-a-third-recording)
uses newly generated frames and the existing saved offset.

## Monitor corrected arrivals against the encoder

Connect **Arrivals** from **Apply conveyor offset** to **Conveyor arrival
window** (`sequence.conveyor_arrival_window`). Connect the same unwrapped
encoder source used by **Project conveyor tracks** to **Encoder**. Set
**Encoder direction** to match the count direction. **Lead counts** and
**Lag counts** set the inclusive window around the corrected arrival in the
direction of travel.

**Due** emits once per track when a fresh query falls inside its window. Its
records include the original crossing, corrected count, qualification
provenance, and the encoder query count and ticket used for the decision.
**Report** shows pending arrivals, arrivals due on the current query, and
misses. A query that jumps past a queued window records `window_skipped`.
An estimate first received after its window closes records `received_late`.

A change in encoder source or a reversal holds the monitor until **Reset**.
Reset clears queued arrivals and the duplicate history. The
[arrival-window replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#watch-corrected-arrivals-on-the-encoder)
shows both a skipped window and a due arrival.

### Audit actual arrival events against downstream latches

Add `--window <block-id>` and `--maximum-trigger-error-counts <counts>` to a
corrected witness audit. Use a detailed receipt from `run --all-images --report`
and select the verifier and its offset block. The encoder source must publish
a ticketed whole count in the same cycle as each **Due** emission. The audit
matches that count and ticket to the source output and checks the event's
original crossing and capture against the paired witness.

`prediction_passed` keeps the corrected estimate's verdict. The `window`
section reports whether the actual event was verified, skipped, received
late, still pending, missing, ambiguous, or outside the trigger tolerance.
For a verified pair it measures signed error as the emitted query count
minus the independent latch count. The command exits 0 when both the
prediction and the window pass. A discrepancy or incomplete replay exits 1.
Invalid inputs exit 2.

For a skipped window or late estimate, `observed_encoder_count` gives the
monitor's encoder count when it reported the miss. The
[lead-count replays](../examples/applications/conveyor_tracking/recorded_encoder/README.md#compare-an-earlier-window-on-two-recordings)
show how an earlier opening can recover a skipped window and how a delayed
estimate can still arrive after the window has closed.

For an offline sequence, set **Cycles per frame** on **Image file** and
advance the encoder source on every cycle. With a value of three, the image
source emits immediately and waits for two cycles between frames. The last
frame ends a finite replay immediately. Intermediate cycles carry no camera
ticket and let **Project conveyor tracks** use its retained snapshot with
each fresh encoder count. This setting measures graph cycles. Absolute replay
timing depends on how the graph is driven. A background acquisition queue
delivers frames to its consumer graph on capture.

The [interleaved replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#replay-encoder-queries-between-camera-frames)
uses this setup to verify two arrival windows while keeping the half-pixel
crossing deadband.

### Replay recorded downstream queries

Use **Recorded encoder queries** (`input.encoder_query_replay`) to replay
irregular count spacing or a missing sample. Set **Path** to an
`encoder_query_replay_v1` JSON file.

```json
{"schema": "encoder_query_replay_v1", "samples": [291, 293, null, 298]}
```

Each array entry occupies one graph cycle. Supply whole, already unwrapped
counts. Repeated counts are valid readings with distinct source tickets.
`null` emits a `missing_reading` report and leaves **Value** and **Ticket**
empty for that cycle. Use **Stop** for finite replay. Keep the query log and
the image source on the same cycle plan when replaying saved acquisitions.
The lookup at camera exposure still uses its own encoder feedback recording.

The [recorded query comparison](../examples/applications/conveyor_tracking/recorded_encoder/README.md#compare-a-recorded-query-with-a-missing-reading)
replays identical camera frames with and without one downstream reading.

Add `--encoder-queries <block-id>` to the window audit to include recorded
reading gaps. The audit matches each populated encoder reading to the fresh
monitor report by count and ticket. It lists consecutive missing cycles and
their known neighboring readings in `window.encoder_queries.gaps`. When a miss
is reported on the first verified query after a bounded gap, the witness row
also carries `preceding_query_gap`.

### Hold arrival output on consecutive missing queries

Connect **Value** and **Report** from the same **Recorded encoder queries**
block to **Encoder** and **Encoder report** on **Conveyor arrival window**.
Set **Missing query hold count** to the number of consecutive explicit
missing reports that should hold the monitor. Zero leaves the hold disabled.
A matching fresh reading clears the streak before the limit is reached.

At the limit, **Report** gives `missing_encoder_query_limit` and the missing
count. **Due** stays suppressed after readings resume. Pulse **Reset** to
clear the hold and discard the old pending arrivals. A reading and report
with mismatched counts, source, or tickets also hold the monitor.
The [encoder hold replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#hold-arrival-output-on-a-missing-query)
demonstrates the setting with one explicitly missing query.

On the reset cycle, **Report** includes the previous hold reason, last
accepted encoder count, and number of pending arrivals discarded. A detailed
receipt lets the window audit show those events in `window.resets`. When a
verified estimate arrives while the monitor is held and has no terminal
event, the audit marks that witness `window_held`. The
[recovery replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#replay-an-explicit-reset-after-an-encoder-hold)
uses a single recorded acknowledgment and shows a later arrival passing.

When Reset clears a nonempty queue, the report lists each discarded track
and its corrected arrival count in `reset.discarded_arrivals`. The audit
reconciles those identities with the preceding fresh pending list and records
a matching witness as `discarded_on_reset`. A discrepancy produces
`reset_pending_mismatch`. See the
[queued-arrival reset replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#trace-a-queued-arrival-discarded-by-reset).

### Hand off one record per due arrival

Connect **Due** to **Unpack conveyor arrivals**
(`sequence.unpack_conveyor_arrivals`). Its **Arrival** output emits one
`conveyor_due_arrival_v1` data record per track, in the batch's original order.
Each record gets a distinct `arrival_ticket` for downstream routing. It
retains the parent `window_query_ticket`, the source capture, the original
crossing and corrected arrival counts, and the offset qualification. The wire
payload also carries the encoder query as `parent_ticket`.

Use **Case select** to route a record field or **Write results** to store
one row per arrival. The unpacker validates the whole batch before emitting
records. A batch can carry up to 1,024 serial arrivals, the graph engine's
per-run stream limit. See the
[arrival handoff replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#route-individual-conveyor-arrivals).

### Map a ticketed arrival to belt coordinates

Connect **Arrival** from **Unpack conveyor arrivals** to **Crossings** on
**Map conveyor crossings**. Connect the planar calibration to **Mapping**.
The arrival record carries its original camera grid through the window.
Keep **Registration** set to **Same frame** when the calibration provides
that camera frame. Select **Fixed grid** for a saved mapping calibrated on the
same pixel raster.

**Mapped** emits one `conveyor_plane_arrival_v1` record containing
`point_physical`, `plane_frame`, and `units`. The arrival and parent encoder
tickets travel with that record. The mapper uses the crossing point and
withholds arrivals outside **Qualified bounds** in camera pixels. The
[belt-coordinate arrival replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#map-ticketed-arrivals-to-belt-coordinates)
shows the full grid and a restricted lower-lane check.

### Route an arrival by physical belt zone

Connect **Mapped** to **Arrival** on **Assign conveyor zone**
(`inspection.assign_conveyor_zone`). Match **Plane frame** and **Units** to the
mapper. Enter up to 32 named rectangles in **Zones**. Each rectangle is
`{"name": "lane_1", "bounds": [min_x, min_y, max_x, max_y]}` in belt coordinates.

The block requires one matching rectangle and verifies both wire tickets
against the arrival record. Points on an edge count as inside. A point shared
by two zones, including their common edge, is held. **Minimum clearance**
specifies the minimum distance to the nearest edge inside the matching
rectangle. Set it using the tolerance established for that station.

Connect **Assigned** to **Case select**, using `value.zone` as the selector
path and the zone names as case values. A held arrival emits only **Report**,
with the reason, matching names and measured clearance when available. The
[belt-zone replay](../examples/applications/conveyor_tracking/recorded_encoder/README.md#route-arrivals-by-physical-belt-zone)
shows the difference between zero and two millimeters of required clearance.
