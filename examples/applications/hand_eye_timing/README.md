# Calibrate hand–eye timing and replay RGB-D measurements

Open [calibrated_timing_replay.json](calibrated_timing_replay.json) and choose
**Run All**. The first block estimates a constant offset from a synthetic
wrist-camera calibration sequence with a known **+5 ms** bias. It fits the
offset and two transforms on training poses, then checks both translation
and rotation on observations withheld from fitting.

The graph sends the approved correction into **Resolve flange pose**. This
second sequence has its own supplied mount and flange poses. It uses the
same simulated clock and injected offset. It consumes the fitted timing
correction alone.

| Replay | Expected result |
| --- | --- |
| Timing fit | Estimate close to +5 ms and pass the held-out closure checks. |
| Depth frames 1 and 2 | Pass. The center landmark is near [130, 200, 920] mm in the robot base. |
| Depth frame 3 | Hold. The runtime pose track has a 60 ms gap and the allowed gap is 25 ms. |

Select **Estimate timing on independent motion** to inspect the candidate
cost profile, fitted offset, per-view closure and held-out gate. Select
**Resolve flange pose** for the capture and corrected query timestamps.
A wired correction takes precedence over the numeric offset. A failed
calibration withholds the correction and the measurement stays inactive.

The calibration target poses and the landmark depth sequence are synthetic.
This example establishes software behavior for a constant offset. Physical
latency, clock agreement, and camera-to-robot measurement accuracy require
separate qualification. [Timing data contract](../../../docs/hand-eye-motion-timing.md)

## Review timing search rejections

Open [timing_search_review.json](timing_search_review.json), choose **Debug**,
and run once. Select **Timing search** in each block's Results tab. All
three fits use the same recorded wrist motion.

| Search | Expected result |
| --- | --- |
| Fit with a bracketed offset | Approves an offset of about +5.005 ms. |
| Search ends before the true offset | Withholds correction because the best sampled point is at 0 ms, the upper search bound. |
| Require a 1 mm cost rise | Withholds correction because the fitted minimum separates from alternatives by about 0.682 mm of weighted cost. |

Both rejected blocks retain the offset profile and the reason in `report`.
An offset shown as a candidate has no effect on the measurement graph
unless the block emits an approved `correction`.

Run `build_example.py` to regenerate the graphs and data. The motion fixture
and depth assets are original examples under the project
[MIT license](../../../LICENSE).
