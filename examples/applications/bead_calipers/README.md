# Bead width calipers

Open [project.json](project.json), then choose **Run all**. Seven dark-edge
calipers measure short, fixed-position sections of three real weld photographs.
Select **Paired-edge bead calipers** and inspect the edge graphics and
`measurements` rows. These show which local edges met the saved width band.

| Capture | Scans between 100 and 155 px | Result |
| --- | ---: | --- |
| B11_1 | 7 of 7 | Pass |
| B13_3 | 6 of 7 | Pass with one rejected scan |
| B04_3 | 0 of 7 | Fail. Some scans pair texture edges inside the bead. |

The preset requires at least 80% passing scans. A fixed search window is
sensitive to bead position and texture. The limits are in pixels and describe
only this replay. The dataset supplies reference masks, with no physical
width calibration or accept/reject labels.

[Hyun Soo Kim's weld images and evaluation masks](<../../Simple Plugins/path_width/weld_bead/SOURCES.md>)
are MIT-licensed and reused without modification. For guided search bands,
see the [SimplePathWidth weld example](<../../Simple Plugins/path_width/weld_bead/README.md>).

Use [bead_calipers.json](bead_calipers.json) for the original generated
fixture with known edge positions.

## Guide the two edge searches

Open [guided_search.json](guided_search.json) and choose **Run All**. The
cyan guide marks the first-edge search and the amber guide marks the
second-edge search. The thicker red or green segment shows the measured
pair and its verdict. The [original project](project.json) uses the same
photos, scan geometry, gradient minimum, and 100–155 px acceptance band.

An edge window is a fractional `[start, end]` along each scan.
`0` is the configured **Start** and `1` is **End**. With a pose input,
both windows follow the pose. The example lets the first edge fall between
5% and 46% of the scan and the second between 68% and 100%. Start with
`[0, 1]` for a full search. Set search windows wide enough for valid part
positions and independent of the width tolerance. An edge outside its
window is unavailable. The width check still judges any pair found.

| Capture | Passing scans, original → guided | Mean absolute width error, original → guided |
| --- | ---: | ---: |
| B11_1 | 7 → 7 | 6.36 → 6.36 px |
| B13_3 | 6 → 7 | 17.42 → 2.60 px |
| B04_3 | 0 → 7 | 75.42 → 4.98 px |

These three captures demonstrate the guide settings. The error column
uses the two ends of the publisher's contiguous mask at the nearest
pixel column as a reference. The inspection reads the photographs.
The mask comparison runs separately and has no physical calibration.
See [per-capture measurements](guided_evaluation.json).

Choose **Results → Validation image sets → Guided weld widths** to replay
the three configured judgments. Run `build_guided_search.py --report` to
regenerate the project and comparison.

## Check where the bead was deposited

Open [center_position.json](center_position.json) and choose **Run All**.
The same guided edges measure both width and center position. The setup
image is B13_3. Its publisher mask gives a median center 25 px before the
scan midpoint. The recipe sets **Target center offset** to −25 px and
**Max center offset** to 8 px. Width limits stay at 100–155 px.

| Capture | Widths in range | Centers in range | Median measured offset | Final result |
| --- | ---: | ---: | ---: | --- |
| B13_3 · setup | 7/7 | 7/7 | −24.19 px | Pass |
| B11_1 | 7/7 | 0/7 | −4.03 px | Fail for center position |
| B04_3 | 7/7 | 0/7 | +38.97 px | Fail for center position |

The violet crosses mark the target centers. Open **Check bead width and
taught center** and inspect each scan's signed **center_offset** from the
scan midpoint and **center_error** from the taught target. Positive values
point toward the scan's End. Both tolerance results appear in the
measurements, including when a single scan violates both limits.

Choose **Results → Validation image sets → Weld width and center position**
for the three ticket checks. The graph sees the unmodified photographs.
Publisher masks are used offline to teach the setup and compare measured
centers. These are image positions for this replay. A production station
needs a fixed camera or a pose from a stable fixture datum before using
image offset to judge the deposited bead.

[Per-scan comparison and source hashes](center_position_evaluation.json) ·
[Image source and MIT license](<../../Simple Plugins/path_width/weld_bead/SOURCES.md>).
Run `python examples/applications/bead_calipers/build_center_position.py`
from the repository root to rebuild the project and comparison.

## Reject clusters of out-of-tolerance scans

Open [rejected_runs.json](rejected_runs.json) and choose **Run All**. The
project uses the same three weld photographs and guided edge searches.
It accepts widths from 131 to 135 px, requires 55% of the scans to pass,
and allows at most one consecutive rejected scan.

| Capture | Passing scans | Rejected scan indices | Longest rejected run | Ticket |
| --- | ---: | --- | ---: | --- |
| B13_3 | 6/7 | 4 | 1 | Pass |
| B04_3 | 4/7 | 0, 3, 6 | 1 | Pass |
| B11_1 | 4/7 | 0, 3, 4 | 2 | Fail |

Open **Check the width and consecutive rejects** to inspect each scan's width
and reason. The filmstrip marks the two adjacent rejects in B11_1 at their
scan starts. Both 4/7 tickets meet the 55% pass-rate limit. Every scan found
an edge pair, so `longest_gap` is zero throughout.

**Maximum rejected run** applies to ordered scan positions. It includes
missing measurements and widths or centers outside tolerance. A passing scan
ends the run. The limit is inclusive, and `-1` disables the additional judgment.
`longest_rejected_run` reports a count of scan positions. Keep the scan spacing
consistent when comparing limits across recipes. The example's pixel limits
illustrate the decision rule on real images. The dataset's masks provide no
production pass/fail labels or physical width calibration.

Choose **Results → Validation image sets → Weld consecutive rejection controls**
to check the three tickets and the expected failure reason.
Run `build_rejected_runs.py` in the app environment to regenerate the project.
[Image source and MIT license](<../../Simple Plugins/path_width/weld_bead/SOURCES.md>).
