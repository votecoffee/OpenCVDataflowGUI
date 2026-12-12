# Pick selectively from a crowded tote

In Results, open **overlay** for the live camera view. In the obstructed
case, magenta shows measured points from the neighboring package inside
the tool sweep. Open **graphics** in Flyaround to inspect the approach in 3D.

Open a project and use **Run once**. Select the picker’s result thumbnail and
open **Flyaround** to inspect the bin, cup, sweep and points used as evidence.
The linked assessments show eligible contacts in green, rejected contacts in
red and unknown clearance in amber. A white ring marks the first-ranked contact.
On the target-only projects, magenta crosses mark observed sweep hits on other
labeled instances.

| Recorded tote | Application | Expected result |
| --- | --- | --- |
| Frame 180 | [Clear from the highest eligible contact](clear_packed_tote.json) · [Assessment](clear_packed_tote.png) | Instance 4, 43.5 mm above the taught floor. |
| Frame 180 | [Request the partly covered package](pick_covered_package.json) · [Assessment](pick_covered_package.png) | One eligible contact on instance 5, 11.8 mm above the floor. Another candidate hits measured depth from instance 2. |
| Frame 113 | [Hold on the obstructed target](hold_occluded_target.json) · [Assessment](hold_occluded_target.png) | No candidate passes on instance 8. Two candidate sweeps hit measured depth from instance 3. |
| Frame 113 | [Allow any visible instance](allow_other_instances.json) · [Assessment](allow_other_instances.png) | Instance 6, 61.3 mm above the taught floor. |

Each pair shares the recorded depth and the same 16 mm suction recipe. The
instance map controls where the picker can propose a contact. Every depth
sample, including the items excluded as targets, still participates in
clearance checks. The recipe uses the publisher's camera intrinsics and a
work volume taught from visible floor patches and a marked footprint.

The instance labels are the publisher's hand annotations. The two frames
were selected to demonstrate different operator decisions. The results
evaluate visible contact geometry and sampled clearance. There are no
published grasp outcomes for these frames.

## Compare which parts get evaluated

Run either of the sampling comparisons below. Both picker blocks read the
same measured depth and publisher instance mask, rank eligible contacts by
height, and share a sealed 64-proposal recipe. Open **overlay** to inspect
camera-space candidates and **graphics** for the native Flyaround. The
comparison image labels every instance, including those without a proposal.

| Capture | Purpose | Expected result |
| --- | --- | --- |
| [Frame 300](sampling_frame300.json) · [Comparison](assets/sampling/frame300_assessment.png) | Preserve the first-ranked contact while finding more alternatives | Instance 5 ranks first in both modes. Per-instance sampling evaluates all five parts and finds eligible contacts on instances 1, 3 and 5. |
| [Frame 140](sampling_frame140.json) · [Comparison](assets/sampling/frame140_assessment.png) | Show how the proposal budget can change the first-ranked part | Highest XY cells samples only instance 1. Per-instance sampling evaluates three parts, with eligible contacts on instances 2 and 3 at this budget. |

Across the five publisher test captures that matched the reference floor,
the 64-proposal mode evaluated **19 labeled parts** with per-instance
sampling and **7** with highest XY cells. Eligible coverage was **9**
and **5**, respectively. At 256 proposals eligible coverage was **14**
and **11**. A sixth test frame failed the fixed floor-calibration check.
See the [study receipt](sampling-study.json) and the [publisher input hashes](sampling-source-identity.json).

[Evidence and input hashes](evidence.json) · [Dataset attribution](ATTRIBUTION.md)

## Find a high contact and evaluate more parts

These live graphs run all three sampling modes on the same measurements.
**Height then instances** probes the highest cells in batches of four.
After finding an eligible contact, it uses the remaining proposals on the
least-evaluated instance labels. Open **Recorded per-part comparison**
for the labeled camera overlays, or inspect **graphics** on any picker
for the native Flyaround.

| Capture | Expected outcome |
| --- | --- |
| [Frame 140](adaptive_sampling_frame140.json) · [Comparison](assets/sampling/frame140_adaptive_assessment.png) | With 32 height probes and 32 per-instance probes, keep the first contact on instance 1 and find eligible contacts on instances 2 and 3. |
| [Frame 300](adaptive_sampling_frame300.json) · [Comparison](assets/sampling/frame300_adaptive_assessment.png) | With four height probes and 60 per-instance probes, keep instance 5 ranked first and find eligible contacts on instances 1 and 3. |

In five calibrated captures, the new mode kept the exact first contact
from height-cell sampling at both measured budgets. At 64 proposals it
found eligible contacts on 10 labeled parts in total. Per-instance sampling
and height cells found contacts on 9 and 5, respectively. These are
offline geometric and clearance results against recorded depth.
[Study receipt](height-then-instances-study.json) · [File hashes](adaptive-sampling-sha256.json)

## Check the floor before proposing a pick

These projects measure first returns marked by **floor_mask** inside the
taught bin footprint. They require at least 10,000 usable returns and
at least half within 2 mm of the taught floor. The witness mask uses
the publisher's background pixels. For a new application, mark likely
visible floor patches on the current depth grid.

| Project | Expected outcome |
| --- | --- |
| [Hold on floor disagreement](hold_floor_disagreement.json) · [Result image](assets/floor/frame104_result.png) | Just one of 168,109 usable returns agrees, and the median offset is −53.7 mm. The block holds at zero evaluated proposals and emits no TCP or pregrasp pose. |
| [Pick with a verified floor](pick_with_verified_floor.json) · [Result image](assets/floor/frame140_result.png) | 83.2% agree. The original first-ranked instance 1 contact is preserved. |

Run once, then inspect **overlay**, **graphics** (Flyaround) and
`report.floor_check`. Teal marks returns within tolerance, blue below
and orange above. The report distinguishes floor disagreement from
too few usable floor returns. The [six-capture receipt](floor-check-study.json)
also records the unguarded frame 104 result, which rated a contact on
instance 4 eligible under the same mismatched teaching.
[Checked assets](floor-check-sha256.json)

Copy the entire WISDOM example folder for an independent portable replay.
Save As copies the sealed recipe and keeps the source images linked.

## Compare one visible floor patch with two

[Open the floor witness project](check_floor_witness_spread.json) or
[inspect the recorded comparison](assets/floor/frame140_witness_comparison.png).
Each branch uses the same original frame 140 measurements and recipe.
The two masks restrict the usable floor witnesses to known, projected
patches, representing what the check sees when other patches are occluded.

| Branch | Expected outcome |
| --- | --- |
| One patch, pooled check | 88.4% of 38,799 returns agree. The original contact on instance 1 ranks first. |
| One patch, quadrant check | Enough returns overall, all from one quadrant. The picker holds before it evaluates a proposal. |
| Two patches, quadrant check | Two quadrants agree and the other two have too few returns to evaluate. The exact original contact ranks first. |

`floor_min_quadrants` enables the quadrant check. A quadrant counts as
observed once it has a quarter of the global minimum return count,
rounded up. Each observed quadrant must meet the agreement threshold.
The overlay numbers the four quadrants. Teal numbers agree, red numbers
disagree, and gray numbers have too few usable returns. Inspect
`report.floor_check.quadrant_check` for the counts and agreement by
quadrant.
[Study receipt](floor-spread-study.json) · [File hashes](floor-spread-sha256.json)

## Compare proposals at the edges and interiors of visible parts

[Open the frame 167 project](interior_seed_frame167.json) or
[inspect the recorded comparison](assets/sampling/frame167_seed_order.png).
Both branches use the same 64-proposal recipe and **Height then instances**
mode. They share eight initial height probes and rank the same first
contact on instance 1.

With **Interior** ordering, the remaining proposals favor a cup-sized
neighborhood inside the visible part mask. Frame 167 returns two
eligible contacts on instance 4 and reduces instance-boundary rejections
from ten to three. The overlay shows the camera-space candidates and the
per-part comparison shows which instances have eligible contacts. Open
**graphics** to look around both sets of proposed contacts in 3D.

Across five calibrated test frames at this budget, this change cuts
instance-boundary rejections from 45 to 9, raises eligible part coverage
from 10 to 11, and keeps every exact first contact. The comparison is
against recorded depth and publisher instance masks.
[Study receipt](seed-order-study.json) · [File hashes](seed-order-sha256.json)

## Try eight proposals before the full search

Both graphs compare an eight-proposal first pass against a full search
using the same **Height then instances** mode, interior ordering and
sealed 64-proposal recipe. The staged block continues the original search
when the first pass finds zero eligible contacts.

| Capture | Expected outcome |
| --- | --- |
| [Frame 167 · Early stop](staged_search_early.json) · [Overlay](assets/sampling/frame167_staged_search.png) | Stop after eight proposals and return one eligible contact on instance 1. The full search returns six contacts across two parts. |
| [Frame 140 · Fallback](staged_search_fallback.json) · [Overlay](assets/sampling/frame140_staged_search.png) | The first eight proposals yield zero eligible contacts. The staged block evaluates 56 more and returns the same candidates and picks as full search. |

Inspect `report.staged_search` for the evaluated first pass and fallback
counts, **overlay** for camera-space evidence and **graphics** for
Flyaround. Setting `first_pass_candidates` to 0 runs the full search.
When a prefix succeeds, an early stop may select a different contact and
produce fewer alternatives. In the five matching-floor captures in this
study, the first-ranked part stayed the same and three first contact
locations matched exactly. [Study receipt](staged-search-study.json) ·
[File hashes](staged-search-sha256.json)

## Explain the search result for each part

Set **review_instances** with the registered instance mask connected.
The camera overlay colors and labels each visible part. Flyaround uses
the same colors for its measured points. Inspect
`report.instance_review` for the observed and searchable depth counts,
the contacts evaluated, and the count for each rejection reason.
Different reasons can be recorded for the same proposal.

| Capture | Expected outcome |
| --- | --- |
| [Frame 167 · Review an early stop](review_staged_instances.json) · [Overlay](assets/instance_review/review_staged_instances.png) | The first pass leaves instances 2 and 3 gray and **Unprobed**, even though each has depth within the search volume. It tries five proposals on instance 4 and marks it **Rejected**. |
| [Frame 113 · Review an obstructed target](review_obstructed_target.json) · [Overlay](assets/instance_review/review_obstructed_target.png) | The picker holds on target 8. Three proposals report measured sweep collisions, and other proposals report contact support, boundary and tilt problems. |

The same review reports missing depth, depth outside the search range,
floor holds, unresolved observations and ranking limits. The original
candidate, contact and clearance reports remain available.
[Study receipt](instance-review-study.json) · [File hashes](instance-review-sha256.json)

## Generate suction targets from measured depth

**Bin foreground** uses the sealed recipe to select measured returns
above the taught floor and inside the bin. **Measure depth components**
groups nearby visible returns and passes its integer labels to the
picker. The picker also receives the original depth for clearance and the
projected floor region for checking the taught calibration.

| Capture | What to inspect |
| --- | --- |
| [Frame 252 · Touching parts](depth_derived_frame252.json) · [Comparison](assets/depth_derived/frame252_assessment.png) | Four of five publisher parts match a depth component. The selected first contact remains on the same part as the annotation-fed replay. |
| [Frame 300 · Five visible parts](depth_derived_frame300.json) · [Comparison](assets/depth_derived/frame300_assessment.png) | Every publisher part matches, with two additional depth components. The picker returns four eligible contacts. |
| [Frame 104 · Shifted floor](depth_derived_frame104.json) · [Comparison](assets/depth_derived/frame104_assessment.png) | Foreground segmentation runs. The downstream floor check holds before it evaluates suction proposals. |

The matching threshold is one-to-one intersection over union of 0.5.
All graphs derive labels from depth at runtime. The publisher masks appear
only on the right side of the saved assessment images and in the offline
study. Inspect **labels** on the component block, **overlay** on the picker,
and **graphics** for Flyaround. Touching parts can merge or fragment.
[Study receipt](depth-derived-study.json) · [File hashes](depth-derived-sha256.json)

## Split touching depth components

Place **Split touching components** between **Measure depth components**
and the suction picker. It splits a label only when it finds separate,
broad interior cores and each resulting part has enough measured area.
Both branches use the same full depth image and the same foreground
pixels. The splitter report maps each source label to its children.
Inspect **core_mask**, the camera overlays and Flyaround to compare
the new boundaries and suction contacts.

| Capture | Expected outcome |
| --- | --- |
| [Frame 167](split_touching_frame167.json) · [Comparison](assets/component_split/frame167_comparison.png) | Match three of four publisher parts after splitting one component. The original graph matched two. |
| [Frame 252](split_touching_frame252.json) · [Comparison](assets/component_split/frame252_comparison.png) | Match all five publisher parts after splitting one component. The original graph matched four. |

The same core radius, 1.5 times the nominal projected cup radius, is
used on both captures. The first suction pixel stays the same in both
branches. Tight or broad contact between surfaces can still leave a
merged component. [Study receipt](component-split-study.json) ·
[File hashes](component-split-sha256.json)
