# Conveyor pick selection

Open [project.json](project.json) and choose **Run All**.
A trained shape matcher locates photographed housings. **Find and select a
conveyor pick** rejects candidates that miss the score or angle limits, have a
neighbor or obstacle in their clearance zone, or extend beyond the image.
It returns the eligible part furthest downstream, using match score to break
position ties. Choose **score** in the `ranking` dropdown to prioritize score.

The filmstrip shows the selected part in yellow, other eligible parts in green,
and rejected parts in red. Open the larger image from the filmstrip. Inspect
the ToolBlock's `candidates` output for each part's score, angle error, obstacle
pixels and blocking neighbors. **Final pick decision** commits the verdict for
the file ticket. No-pick frames emit a candidate report and no `pose`.

| Ticket | Expected result |
| --- | --- |
| `01_downstream.png` | Pick (363, 286), the downstream candidate, even though its match score is lower. |
| `02_obstacle.png` | Pick (138, 130). Blue obstacle pixels block the downstream clearance ring. |
| `03_angle.png` | Pick (138, 130). The downstream part is 35° from nominal and exceeds the 12° limit. |
| `04_neighbors.png` | Pick (138, 130). The two downstream housings block each other. |
| `05_no_pick.png` | No pick. The upstream part is blocked and the downstream part is misoriented. |
| `06_empty.png` | No pick. No housings are detected. |

Use **Results → Validation image sets → Conveyor pick controls** for the six
expected verdicts. The two failures require the code `no_pick_candidate`.
The [earlier 25-part project](conveyor_pick.json) is also available and uses an
explicit rectangular obstacle mask.

![Conveyor replay with an obstacle adjacent to the downstream housing](assets/02_obstacle.png)

## Reuse the ToolBlock

1. Choose **ToolBlocks → Import ToolBlock** and select
   [conveyor_pick.toolblock.json](toolblocks/conveyor_pick.toolblock.json).
   Connect an 8-bit ticketed image to `image` and an aligned grayscale obstacle
   mask for that image to `occupancy`. The mask uses nonzero pixels for occupied
   cells. The example's blue threshold is specific to its controlled images.
2. Adjust the matcher training and search inside the ToolBlock for your part.
   [reference.png](assets/reference.png) reproduces the bundled training.
   Set the matcher's internal threshold at or below the external `min_score`
   so lower-scoring matched parts can still block their neighbors. Leave
   sufficient headroom in the matcher limit to detect all parts in view.
3. Set the `footprint` rectangle relative to the matched pose origin and its
   `clearance` margin in local pixels. Configure the angle target and tolerance,
   part symmetry, and downstream direction. `[0, 1]` points down the image.
   Expose `region` in the block configuration if you need to restrict eligible
   pose origins to a particular belt area.
4. Connect `candidates` to a **Final ticket judgment** if you need a verdict even
   when the image has no pick. Use `pose` or `selected` for an accepted pick.
   The example requires an occupancy mask. Set `require_occupancy` to false
   only when clearance against detected neighbors alone is appropriate.

This example uses a [real T-LESS part photograph](SOURCES.md) on a composited
belt. The expected positions and angles come from the image generator. The
ToolBlock returns an image-plane candidate. Physical picks require calibrated
camera-to-robot coordinates, timing or encoder alignment for a moving belt,
and clearance qualification for the actual gripper and scene.

Run `build_example.py` in the app environment to regenerate the assets and
project from the adjacent [tray orientation source](../tray_orientation/SOURCES.md).
The published replay and exported ToolBlock carry their own runtime assets.

## Reject an obstruction over a matched part

Open [occlusion_review.json](occlusion_review.json) and choose **Run All**.
The selector can use a same-ticket **Occlusion** mask to count marked
pixels inside the part's projected footprint. **Occupancy** checks the
surrounding clearance ring. In this controlled replay the same blue
obstruction mask supplies both checks.

| Capture | Outcome |
| --- | --- |
| `01_downstream.png` | Select the downstream housing at (363, 286). |
| `07_downstream_occluded.png` | Select the upstream housing. The downstream match still scores 0.936 and its ring has zero obstacle pixels, but 168 marked footprint pixels exceed the 2% limit. |
| `08_both_occluded.png` | No pick. Both parts are detected and both exceed the footprint limit. |
| `02_obstacle.png` | Select the upstream housing. The downstream part has zero masked footprint pixels and 104 occupied ring pixels. |

Set **Maximum occluded fraction** to the fraction of the footprint you can
accept. The selector includes pixels inside the projected rectangle in the
denominator. The report exposes `occluded_pixels`, `footprint_pixels` and
`occluded_fraction` for each candidate when measured. Rejected footprints
have a red outline and their measured fraction on the filmstrip. The no-pick
case includes `footprint_occluded` in its ticket reasons.

**Require occlusion mask** makes the selector require this evidence. Supply
a same-grid uint8 mask whose nonzero pixels indicate obstructions over the
part. A supplied all-zero mask means the producer observed no obstruction.
Qualify that producer with representative views, poses and obstructions.
These results measure coverage of an image-plane rectangle on a controlled
composite. [Source and license](SOURCES.md).

Run **Results → Validation image sets → Conveyor occlusion controls** to
check all four saved outcomes. Use `build_occlusion_review.py --report` to
rebuild the project and [ring-only and occlusion results](occlusion_evaluation.json).

## Require observed clearance before ranking

Open [ring_observation.json](ring_observation.json) and choose **Run All**.
The selector requires at least 97% of each projected clearance ring to be
observed. The purple patches simulate missing evidence. The blue patch
represents a detected obstacle. Both conditions can disqualify a candidate
and the report gives a separate reason for each.

| Ticket | Downstream ring observation | Downstream occupied pixels | Selection |
| --- | ---: | ---: | --- |
| Clear baseline | 100% | 0 | Downstream |
| Downstream ring partly unobserved | 94.1% | 0 | Upstream |
| Both rings partly unobserved | 94.1% | 0 | No selection. Upstream is also below the limit at 90.1%. |
| Visible blue obstacle | 100% | 104 | Upstream |

Open **Rank picks with observed clearance → Candidates** for each ring's
total pixels, observed pixels, observed fraction and rejection reasons.
The filmstrip labels candidates with low observation. The **Conveyor clearance
evidence controls** validation set checks all four ticket outcomes.

Connect a same-grid, same-ticket monochrome uint8 **Observed** mask with
nonzero pixels where the clearance measurement has evidence. Keep the
**Occupancy** mask for detected obstacles. The fraction is measured outside
the candidate footprint and inside its outer clearance polygon. A positive
limit requires observation evidence, and a zero limit disables that judgment.
The 97% setting illustrates the rule on the composited T-LESS replay.
The colored edits are deliberate controls with known locations.
[Source and license](SOURCES.md) · [Patch provenance](ring_observation_provenance.json).
Run `build_ring_observation.py` in the app environment to regenerate the companion.
