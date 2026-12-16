# Track conveyor parts at the recorded encoder position

Open [conveyor_encoder_replay.json](conveyor_encoder_replay.json) and choose
**Run All**. The source reads 15 original synthetic frames with exposure
timestamps. The encoder has its own clock. Paired triggers establish its
clock conversion, then **Encoder at capture time** returns an unwrapped count
with the original image ticket.

| Capture | Result to inspect |
| --- | --- |
| `frame_00.png` and `frame_01.png` | The camera sees counts 252 and 258 across rollover of the 256-count counter. |
| `frame_04.png` | The second part is missed by the detector. Its predicted position remains on its original track. |
| `frame_07.png` | A 100 ms encoder bracket exceeds the 35 ms limit. Detection and tracking have no output event for this frame. |
| `frame_08.png` | The two tracks retain their IDs and advance 12 pixels from the last accepted frame. |
| `frame_14.png` | The second track remains available beyond the camera view. Its status distinguishes that prediction from a visible detection. |

Select **Encoder at capture time** to inspect the source and converted timestamps
and the raw and unwrapped bracket counts. Select **Track conveyor parts** for
the overlay and the `tracks` output. Only observed in-frame poses appear on
**Poses**. The example uses one pixel of forward belt motion per encoder count.

[build_example.py](build_example.py) regenerates the MIT synthetic images and
recordings. See the [recorded conveyor guide](../../../../docs/encoder-at-capture.md)
for the input formats, rollover limits and wiring.

## Update tracks between camera frames

Open [conveyor_projection_replay.json](conveyor_projection_replay.json) and
choose **Run All**. A separate encoder query arrives three counts after each
recorded exposure. **Project conveyor tracks** uses the latest camera snapshot
and reports the original capture ticket alongside each query result.

- During the feedback gap on frame 7, the query projects the snapshot from
  `frame_06.png` forward by 9 pixels.
- On frame 12, the second part is projected outside the camera field.
- From frame 13, that part is withheld because it has traveled more than
  18 pixels since its last actual detection.

Select **Conveyor projection** to see the camera field and the projected
positions beyond it. These camera-plane predictions use the retained snapshot.
[build_projection.py](build_projection.py) adds this
variant to a fresh recorded conveyor case.

## Report a downstream crossing

Open [conveyor_crossing_replay.json](conveyor_crossing_replay.json) and choose
**Run All**. The finite inspection line at X = 141 spans the second conveyor
lane beyond the 140-pixel camera field. On the query after `frame_12.png`, the second track crosses
at **[141, 62.5] pixels** between encoder counts **321 and 327**. Its estimated
crossing count is **326** after rounding to a whole count.

Open **Inspection line** to see the camera boundary, the line, and the
projected positions. **Crossings** emits a batch on the crossing query and
includes the two encoder query tickets and source camera tickets. **Report**
keeps the cumulative count and most recent crossing batch after the run.
[build_crossing.py](build_crossing.py)
adds this example to a fresh projection case.

## Teach the belt motion

Open [conveyor_taught_motion_replay.json](conveyor_taught_motion_replay.json)
and choose **Run All**. **Teach conveyor motion** fits one signed motion
vector from two target passes, each with its own starting position.
The synthetic teaching file recovers **[1, 0] pixels per count** and the
held-out views qualify the vector before tracking starts. The downstream
crossing remains at encoder count **326**.

To inspect a failed calibration, open a copy of the project and select
[`teach_conveyor_slip.json`](assets/teach_conveyor_slip.json) in the teach
block. One held-out point is displaced by **2.5 pixels**, so the block
withholds the motion calibration and the tracker holds. The report identifies
the affected pass and observation.

[build_motion_teaching.py](build_motion_teaching.py) creates the teaching
files and the taught-motion variant from a fresh crossing case. See the
[teaching contract](../../../../docs/encoder-at-capture.md#teach-pixels-per-encoder-count).

## Map a crossing to the belt plane

Open [conveyor_belt_plane_replay.json](conveyor_belt_plane_replay.json) and
choose **Run All**. Select **Map conveyor crossings** and inspect **Mapped**.
The generated belt calibration maps the same **[141, 62.5] px** crossing to
**[60.5, 26.25] mm** in `conveyor_belt`. The record retains the estimated
encoder count **326**, both encoder query tickets, and the source camera tickets.

The fixture uses a known affine mapping with a declared rectangle that extends
to X = 150. To see the default guard, clear **Qualified bounds** to `[]`,
apply the edit and run the project again. **Report** shows
`outside_qualified_bounds` and **Mapped** emits no ticket. The example's custom
rectangle represents known synthetic geometry. A real conveyor needs measured
support for the region where arrivals will be reported.

[build_plane_crossings.py](build_plane_crossings.py) generates the project and
its small calibration profile from the taught-motion replay.

## Check the arrival against a downstream witness

Open [conveyor_verified_crossing_replay.json](conveyor_verified_crossing_replay.json)
and choose **Run All**. **Verify conveyor crossings** compares the predicted
arrival at encoder count **326** with a separately generated witness at **326**.
The **Verified** output retains the prediction ticket and includes the witness
ID, count, and signed error. The belt-plane branch still shows the predicted
position.

To replay a late sensor reading, select
[`downstream_witness_late.json`](assets/downstream_witness_late.json) in the
verification block and rerun. The witness count **333** is **7 counts later**
than the prediction, beyond the configured **2-count** tolerance. **Report**
shows `conveyor_witness_error_exceeded` and **Verified** emits no batch.

[build_witness_replay.py](build_witness_replay.py) generates the witness files
from the fixture geometry and a known artificial delay. The files simulate
paired downstream sensor readings. See [the witness recording contract](../../../../docs/encoder-at-capture.md#verify-predicted-arrivals-against-recorded-measurements).

## Audit witness coverage after replay

The nominal recording gives one verified pair. For a missed-arrival control,
set **Verify conveyor crossings → Path** to
[`assets/downstream_witness_unpredicted.json`](assets/downstream_witness_unpredicted.json)
and save a project copy beside the original. This generated file adds a
downstream sensor reading paired with `frame_14.png`. That capture was replayed
but produced no prediction. Record **Run All** with the API's `run --all-images
--report` command, then use `audit-conveyor-witnesses` on the receipt. The audit
reports one verified pair and one missed prediction. See the
[complete-replay commands](../../../../docs/encoder-at-capture.md#audit-the-complete-replay).

For a known cause, return to the nominal witness file and set **Downstream
inspection line → Maximum bracket counts** to **4**. The six-count bracket
between **321** and **327** is discarded. The line's **Report** records
`bracket_too_wide` during that query. The complete-replay audit attaches the
record to the missed witness on `frame_12.png`.

## Hold a crossing caused by a camera update

Open [conveyor_reanchored_crossing_replay.json](conveyor_reanchored_crossing_replay.json).
This control shifts one generated detection five pixels downstream in
`frame_06.png`. Step through that frame and open **Downstream inspection line
→ Report**. The two sampled centers lie on opposite sides of X = 102. After
rewinding the newer center using the encoder motion, the bracket begins on the
same side as the newer center. The line reports
`encoder_motion_does_not_bracket` and emits no crossing for that track.

The [builder](build_reanchored_crossing.py) creates the shifted frame and
project using the original recording. To see a valid arrival at the same line,
replace `assets/reanchored/frame_06.png` with `assets/frame_06.png` in a saved
copy and replay.

## Compare arrival estimates before and after a camera update

Open [conveyor_crossing_agreement_replay.json](conveyor_crossing_agreement_replay.json)
and step through `frame_06.png`. Both trajectories reach the line at X = 106
between counts 285 and 291. The earlier prediction crosses at 290.5, and the
updated prediction crosses at 285.5. The upper line reports the five-count
shift and emits the rounded arrival count 286. The lower line has
**Maximum estimate shift counts** set to **2** and reports
`crossing_estimate_shift_exceeded` without emitting a crossing.

The two line blocks receive the same projection and use the same shifted
image as the camera-update guard example.
[build_crossing_agreement.py](build_crossing_agreement.py) builds the comparison.

## Summarize timing across arrivals

Open [conveyor_witness_repeatability_replay.json](conveyor_witness_repeatability_replay.json).
Its inspection line spans both lanes of the nominal replay. The generated
witness file records the lower lane one encoder count late and the upper lane
five counts late. The two-count threshold passes the lower lane and holds the
upper one.

Generate a complete receipt and audit it to see both readings in `timing`.
The mean signed error is **+3 counts**, the sample standard deviation is
**2.83 counts**, and `upper_lane_latch` has the largest error.

```text
opencv-dataflow-api run conveyor_witness_repeatability_replay.json --all-images --report repeatability-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses repeatability-run.json --witnesses assets/downstream_witness_repeatability.json --block witness
```

Both commands report a negative result for this deliberate tolerance failure.
[build_witness_repeatability.py](build_witness_repeatability.py) builds the
project and its witness file from the existing generated conveyor case.

## Qualify an offset on a separate recording

Use [the fit project](conveyor_offset_fit_replay.json) and
[the held-out project](conveyor_offset_holdout_replay.json). The fit recording
has two witnesses three counts late. The holdout uses newly generated images
with different starting positions and latched errors of four and three counts.

```text
opencv-dataflow-api run conveyor_offset_fit_replay.json --all-images --report fit-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses fit-run.json --witnesses assets/offset_fit_witnesses.json --block witness > fit-audit.json
opencv-dataflow-api run conveyor_offset_holdout_replay.json --all-images --report holdout-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses holdout-run.json --witnesses assets/offset_holdout_witnesses.json --block witness > holdout-audit.json
opencv-dataflow-api qualify-conveyor-offset fit-audit.json holdout-audit.json --maximum-residual-counts 1
```

The raw verification commands exit 1 for the deliberately late arrivals and
still write evidence. Run the commands separately so those exit codes do not
stop the sequence. The qualification estimates **+3 counts** from the fit
audit and applies it to the holdout predictions for comparison. The largest
held-out residual drops from **4 to 1 count**. Change the residual limit to
**0** to see the candidate withheld.

[build_witness_offset.py](build_witness_offset.py) generates the held-out image
sequence, both witness files, and the two projects.

## Apply the qualified offset in a graph

Open [conveyor_offset_application_replay.json](conveyor_offset_application_replay.json)
and choose **Run All**. **Downstream inspection line** reports raw crossings
at **288** and **326**. **Apply conveyor offset** reads the saved qualification
and emits arrival estimates at **291** and **329**. Its report shows both
counts and the fit and holdout IDs. Select `offset_frame_06.png` or
`offset_frame_12.png` during replay to inspect each result.

This project replays the same held-out images used to qualify the supplied
offset. [build_arrival_offset_replay.py](build_arrival_offset_replay.py)
builds the qualification file and project from the two recorded runs.


### Compare the original and corrected errors

Run the application project with a new detailed receipt and audit the corrected
verifier.

```text
opencv-dataflow-api run conveyor_offset_application_replay.json --all-images --report arrival-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses arrival-run.json --witnesses assets/offset_holdout_witnesses.json --block arrival_witness --offset arrival_offset
```

The original verifier holds both arrivals against the two-count tolerance.
The corrected verifier passes both. The audit reports the largest original
error of **4 counts** and the largest corrected error of **1 count** for the
same two witnesses. The replay can exit 1 because the graph also runs the
original verifier. It still writes the completed receipt.


## Check the offset on a third recording

Open [conveyor_offset_independent_replay.json](conveyor_offset_independent_replay.json).
The two generated parts start in different positions from the fit and holdout
recordings. They use the same camera geometry, inspection line, and three-count
qualification.

```text
opencv-dataflow-api run conveyor_offset_independent_replay.json --all-images --report independent-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses independent-run.json --witnesses assets/offset_independent_witnesses.json --block arrival_witness --offset arrival_offset --qualification assets/conveyor_arrival_qualification.json
```

The two original errors are **2 and 4 counts** late. The corrected errors
are **−1 and +1 count**. Both corrected arrivals pass and the audit confirms
the new recording shares no capture identities with the qualification. Use
[build_independent_offset_replay.py](build_independent_offset_replay.py) to
rebuild the generated control.

## Watch corrected arrivals on the encoder

Open [conveyor_arrival_window_replay.json](conveyor_arrival_window_replay.json)
and choose **Run All**. **Conveyor arrival window** uses an inclusive window of
one count before through one count after each arrival.

- The first estimate is due at **287**. The encoder advances from **285** to
  **291**, skipping the entire window from **286** through **288**.
- The second estimate is due at **327**. The query at **327** is inside its
  window, so **Due** emits the arrival once.

Use **Report** for the final totals. Step through frames 06 and 12 to review
the respective missed and due events.
[build_arrival_window_replay.py](build_arrival_window_replay.py) builds the example
from the independent offset-check recording.

### Compare events to downstream latches

```text
opencv-dataflow-api run conveyor_arrival_window_replay.json --all-images --report window-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses window-run.json --witnesses assets/offset_independent_witnesses.json --block arrival_witness --offset arrival_offset --qualification assets/conveyor_arrival_qualification.json --window arrival_window --maximum-trigger-error-counts 1
```

The audit exits 1. Both corrected estimates pass, but the first window is
skipped. The emitted query at **327** is **1 count before** the second latch.
On a saved copy, set **Lag counts** to **4** and record a new run. The first
event then occurs at **291**, or **5 counts after** its latch. A trigger
tolerance of **4** still rejects that event. A tolerance of **5** accepts both
recorded events.

## Compare an earlier window on two recordings

Open [Conveyor arrival lead comparison](conveyor_arrival_lead_comparison.json)
and choose **Run All**. The two monitors share the same estimates and encoder
queries. **Baseline arrival window** opens one count early. **Earlier arrival
window** opens two counts early. Both close one count after the estimate.

Repeat with the [shifted-query recording](conveyor_arrival_lead_holdout.json).
The generated parts start at new positions, and encoder queries start at
257 instead of 255, with the same six-count spacing.

| Recording | One lead count | Two lead counts |
| --- | --- | --- |
| Comparison | Skips the 287 window at query 291. Verifies the trigger at 327. | Verifies triggers at 285 and 327, each one count before its latch. |
| Shifted query | Receives the 295 estimate late at query 299. Verifies the trigger at 329. | Still receives the first estimate at 299. Verifies the trigger at 329. |

Save a detailed receipt and audit the earlier window with a one-count trigger
tolerance. These commands use the shifted-query recording. The audit exits 1
and reports `received_late` with `observed_encoder_count` 299. The count of
293 was inside the earlier window, and the estimate only reached the monitor
after that query.

```text
opencv-dataflow-api run conveyor_arrival_lead_holdout.json --all-images --report lead-holdout-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses lead-holdout-run.json --witnesses assets/arrival_lead_holdout_witnesses.json --block arrival_witness --offset arrival_offset --qualification assets/conveyor_arrival_qualification.json --window earlier_window --maximum-trigger-error-counts 1
```

Run the commands separately. The programmed feedback gap and the raw
verifier can make the replay exit 1 even when it writes a complete receipt.
Use `--window arrival_window` to audit the baseline monitor. For the first
project, use its own receipt and `assets/offset_independent_witnesses.json`.
The shifted-query frames and latch labels are synthetic. The
[builder](build_early_arrival_replays.py) recreates both projects from the
original arrival-window replay.

## See where the crossing estimate waited

Open [Conveyor crossing deadband](conveyor_crossing_deadband_replay.json) and
choose **Run All**. Both branches use the shifted recording, the same directed
line, a two-count agreement limit, and arrival windows set to two lead counts
and one lag count. Compare **Inspection line · 0.50 px deadband** with the
quarter-pixel branch.

At encoder query **293**, the first part projects to **x = 105.5 px**, half a
pixel beyond the line at **x = 105 px**. The half-pixel branch reports
`crossing_waiting_in_deadband` and only emits its estimate at query **299**,
after the window closed. The quarter-pixel branch qualifies the same crossing
at **293**. Its two arrival events occur at **293** and **329**, each one count
before its recorded latch.

```text
opencv-dataflow-api run conveyor_crossing_deadband_replay.json --all-images --report deadband-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses deadband-run.json --witnesses assets/arrival_lead_holdout_witnesses.json --line crossing --offset arrival_offset --block arrival_witness --window earlier_window --maximum-trigger-error-counts 1
opencv-dataflow-api audit-conveyor-witnesses deadband-run.json --witnesses assets/arrival_lead_holdout_witnesses.json --line tighter_crossing --offset tighter_offset --block tighter_witness --window tighter_window --maximum-trigger-error-counts 1
```

Run the commands separately. The baseline audit exits 1 and attaches the
deferred query to the first latch. The quarter-pixel audit exits 0. The
[camera-update agreement replay](#compare-arrival-estimates-before-and-after-a-camera-update)
provides the companion control. Set both line deadbands there to 0.25 px to
see the two-count agreement guard still hold a five-count estimate shift.

[build_crossing_deadband_replay.py](build_crossing_deadband_replay.py) builds
the comparison from the shifted-query replay.

## Replay encoder queries between camera frames

Open [Interleaved conveyor encoder replay](conveyor_interleaved_encoder_replay.json)
and choose **Run All**. **Image file** emits the first frame immediately and
then one frame every three cycles. The encoder advances by two counts each
cycle. The original camera images and timestamps are reused, so the 15 frames
keep their six-count spacing while the graph receives 43 encoder queries.

The crossing still waits inside the half-pixel deadband at query **293**.
The next query at **295** uses the retained `lead_holdout_frame_06.png` camera
ticket. It confirms the crossing and emits the arrival one count after its
latch. The second arrival emits at **329**, one count before its latch. The
two-count estimate agreement limit stays enabled.

```text
opencv-dataflow-api run conveyor_interleaved_encoder_replay.json --all-images --report interleaved-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses interleaved-run.json --witnesses assets/arrival_lead_holdout_witnesses.json --block arrival_witness --offset arrival_offset --qualification assets/conveyor_arrival_qualification.json --window earlier_window --maximum-trigger-error-counts 1
```

Run the commands separately. The feedback-gap control can make the replay
exit 1 after it writes the complete receipt. The window audit verifies both
triggers. [build_interleaved_encoder_replay.py](build_interleaved_encoder_replay.py)
builds the project from the shifted-query replay.

## Compare a recorded query with a missing reading

Open [Irregular encoder queries](conveyor_encoder_queries_irregular.json) and
[Missing encoder query](conveyor_encoder_queries_missing_sample.json). Both
use the same camera cadence, half-pixel deadband, and arrival-window settings.
**Recorded encoder queries** supplies one entry per cycle from a JSON file.

| Replay | Cycle 20 | First arrival | Second arrival |
| --- | --- | --- | --- |
| Irregular | Emits count 294 | Trigger at 294, exactly at its latch | Trigger at 329, one count early |
| Missing sample | Reports `missing_reading` | Estimate arrives at 298 after the window closed | Trigger at 329, one count early |

Use **Run All** or save a detailed receipt and audit either project:

```text
opencv-dataflow-api run conveyor_encoder_queries_missing_sample.json --all-images --report missing-query-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses missing-query-run.json --witnesses assets/arrival_lead_holdout_witnesses.json --block arrival_witness --offset arrival_offset --qualification assets/conveyor_arrival_qualification.json --window earlier_window --maximum-trigger-error-counts 1 --encoder-queries query
```

Run the commands separately. The programmed feedback-gap and original
verifier can make the replay exit 1 after writing a complete receipt. The
window audit also exits 1 for the missing-sample case. It verifies both
corrected estimates and identifies the first arrival as `received_late`. Its
`preceding_query_gap` shows the missing cycle 20 between observed counts
293 and 298. Use the irregular project's receipt to see both events verify
with an empty gap list.
[build_recorded_query_replays.py](build_recorded_query_replays.py) creates
both projects and the paired synthetic query logs.

## Hold arrival output on a missing query

Open [Encoder query hold](conveyor_encoder_query_hold_replay.json) and choose
**Run All**. Both arrival monitors receive the same corrected estimates and
encoder counts. The hold monitor also receives query reports, and its
**Missing query hold count** is set to one.

- At cycle **20**, the recorded query is missing. **Arrival window · hold on
  gap** reports `missing_encoder_query_limit` immediately.
- When readings resume at count **298**, the hold stays latched. The observe
  monitor records the first arrival as late and still emits the second at
  **329**. The held monitor emits no due arrivals.
- Set **Recorded encoder queries** to
  `assets/encoder_queries_irregular.json` and restart the replay to see both
  monitors emit at **294** and **329**. In a running graph, a **Reset** pulse
  also clears the hold and discards old pending arrivals.

[build_encoder_query_hold_replay.py](build_encoder_query_hold_replay.py) builds
this project from the missing-query control.

## Replay an explicit reset after an encoder hold

Open [Encoder query recovery](conveyor_encoder_query_recovery_replay.json)
and choose **Run All**. The guarded window holds at cycle 20 and stays held
through cycle 23, even though encoder readings resume at cycle 21. The
**Replay operator reset** case block selects cycle 24. **Recorded reset
acknowledgment** reads the saved boolean acknowledgment and pulses **Reset**
once.

At cycle 24 the window report records the previous hold reason, last encoder
count (**293**), and number of discarded pending arrivals. The first estimate
reached the window during the hold. The next valid arrival emits at count
**329**, one count before its latch.

```text
opencv-dataflow-api run conveyor_encoder_query_recovery_replay.json --all-images --report recovery-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses recovery-run.json --witnesses assets/arrival_lead_holdout_witnesses.json --block arrival_witness --offset arrival_offset --qualification assets/conveyor_arrival_qualification.json --window guarded_window --maximum-trigger-error-counts 1
```

Run the commands separately. The audit records the first arrival as
`window_held`, the reset in `window.resets`, and the subsequent event as
verified. [build_encoder_query_recovery_replay.py](build_encoder_query_recovery_replay.py)
builds the control from the encoder query hold project.

## Trace a queued arrival discarded by Reset

Open [Conveyor reset discards a queued arrival](conveyor_encoder_reset_discard_replay.json)
and choose **Run All**. Both windows open at the corrected arrival count.
Cycle 20 reads **294** and queues the first estimate for **295**. The query
log omits cycle 21. On cycle 24, the reset report names the queued track and
its arrival count. The guarded window emits the second arrival at **329**.

```text
opencv-dataflow-api run conveyor_encoder_reset_discard_replay.json --all-images --report reset-discard-run.json --summary
opencv-dataflow-api audit-conveyor-witnesses reset-discard-run.json --witnesses assets/arrival_lead_holdout_witnesses.json --block arrival_witness --offset arrival_offset --qualification assets/conveyor_arrival_qualification.json --window guarded_window --maximum-trigger-error-counts 1
```

Run the commands separately. The window audit classifies the first arrival
as `discarded_on_reset` and verifies the second. Use `--window earlier_window`
to audit the observe-only branch, which reports the first arrival as
`window_skipped`. [build_reset_discard_replay.py](build_reset_discard_replay.py)
builds this project from the recovery replay.

## Route individual conveyor arrivals

Open [Arrival handoff](conveyor_arrival_handoff_replay.json) and choose **Run
All**. **Unpack conveyor arrivals** issues a distinct ticket per due track.
Inspect the **Arrival** record for the parent encoder query, source capture,
crossing count, corrected arrival count, and qualification. **Case select**
routes the event at count **294** through **Default** and the event at **329**
through **Case 1**.

Set **Recorded encoder queries** to
`assets/encoder_queries_missing_sample.json` and restart to exercise the
guarded branch. The hold suppresses the arrival stream. For a local result
file, connect **Arrival** to **Write results** and choose the path.
[build_conveyor_arrival_handoff.py](build_conveyor_arrival_handoff.py) builds
the routing project from the encoder hold replay.

## Map ticketed arrivals to belt coordinates

Open [Arrival belt coordinates](conveyor_arrival_plane_replay.json) and choose
**Run All**. Both mapping branches use the generated fixed-grid calibration
with 0.5 mm per pixel and a physical origin at pixel `[20, 10]`.

| Encoder query | Full-grid belt coordinates | Lower-lane branch |
| --- | --- | --- |
| 294 | `[42.5, 26.25]` mm | Maps the arrival |
| 329 | `[42.5, 9.75]` mm | Reports `outside_qualified_bounds` |

The lower-lane branch qualifies camera rows from 40 through 89. The **Mapped**
record retains the same arrival and encoder tickets along with the original
camera grid. [build_conveyor_arrival_plane.py](build_conveyor_arrival_plane.py)
adds both branches to the handoff replay.

## Route arrivals by physical belt zone

Open [Arrival belt zones](conveyor_arrival_zones_replay.json) and choose **Run
All**. Both branches use the same calibrated points and two rectangular zones
in millimeters. Compare **Assign belt zone · 0 mm clearance** with
**Assign belt zone · 2 mm clearance**.

| Encoder query | Matching zone | Nearest edge | With 2 mm required |
| --- | --- | --- | --- |
| 294 | `lower_lane` | 2.50 mm | Routes to **Case 1** |
| 329 | `upper_lane` | 1.25 mm | Held with `conveyor_zone_edge_clearance` |

**Case select** reads `value.zone` from the assigned arrival. The held arrival
emits a report with its original ticket and does not activate Case select.
The replay uses generated geometry and routes only to data connectors.
[build_conveyor_arrival_zones.py](build_conveyor_arrival_zones.py) adds the
assignment and routing branches to the belt-coordinate project.

### Review each arrival and its route in a saved receipt

```text
opencv-dataflow-api run conveyor_arrival_zones_replay.json --all-images --capture-emissions map_both_lanes:mapped --capture-emissions guarded_zones:report --capture-emissions guarded_zones:assigned --capture-emissions lane_route:case_1 --capture-emissions lane_route:case_2 --report belt-zones-run.json --summary
opencv-dataflow-api audit-conveyor-zones belt-zones-run.json --mapper map_both_lanes --zone-block guarded_zones --route lane_route --case lower_lane=case_1 --case upper_lane=case_2
```

The command writes the complete receipt and exits 1 because the replay includes
expected failures, including the guarded hold. Match `emission_packets` by
`payload.ticket` within each cycle. The packet from `map_both_lanes:mapped`
identifies the encoder count and calibrated point. The packet from
`guarded_zones:report` records the zone candidates and
clearance. Count 294 has the same arrival and parent encoder tickets on
`lane_route:case_1`. Count 329 still has a report packet, with both route lists
empty. If two arrivals share an encoder query in another run, their child
tickets distinguish them even within a single cycle.

Run the audit separately. It exits 0 when the complete receipt accounts for
both mapped arrivals, including the hold. Exit 1 identifies incomplete
capture, duplicate tickets, missing or inconsistent reports, or a route that
differs from the supplied case map. To exercise a routing error, swap the two
**Cases** values in a copy of the graph and rerun both commands with a fresh
receipt path. The audit flags count 294 on `case_2`, where the supplied map
expects `case_1`.

### Verify the replay against labeled arrivals

```text
opencv-dataflow-api audit-conveyor-zones belt-zones-run.json --mapper map_both_lanes --zone-block guarded_zones --route lane_route --case lower_lane=case_1 --case upper_lane=case_2 --expectations assets/belt_zone_expectations.json
```

The [synthetic expectation file](assets/belt_zone_expectations.json) calls
for count 294 to be assigned to `lower_lane` and count 329 to be held for
edge clearance. Labels match the camera source and capture value, encoder
query count, and calibrated point within 0.25 mm. This allows comparison
across runs that issue new arrival tickets. The result reports missing or
unexpected arrivals, ambiguous matches, position drift, and changed outcomes.

| Change to a saved copy | Expected finding |
| --- | --- |
| Set **Minimum clearance** on **Assign belt zone · 2 mm clearance** to 0 mm | Both arrivals route correctly, but count 329 no longer meets its expected hold. |
| Set **Qualified bounds** on **Map arrival · full grid** to `[0, 40, 139, 89]` | Count 294 still routes. The expected arrival at count 329 is missing. |

Rerun the capture command for each control using a new receipt path. Auditing
with `--expectations` returns exit 1 for both controls.
