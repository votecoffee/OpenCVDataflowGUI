# T-LESS industrial mesh picking

A complete six-pick example using **T-LESS part 13 CAD geometry**, original
dataset pose/camera/visibility labels, and a new authored Gazebo bin arrangement.
The parts are full meshes with annular tops, rather than box visuals.

The current app loads its bundled SimpleBinPicking directly. The recorded
review runs from files. Use the separate matched ROS environment for live
simulation.

## Usage

Open [project.json](project.json) and Run once. **Recorded bin-grid pick** uses
the native flyaround point-cloud thumbnail. Select **Cell** 1..6. Its **motion**
output shows phase-colored planned paths and pink measured-joint FK dots;
**motion_summary**, **before** and **after** are review images. Green/red expected
surface samples show found/missing trained geometry. Feedback FK uses the same
robot model; it is not independent TCP metrology.

The other blocks show the finished grid, summary and an **original real T-LESS
ground-truth view**. Its source cloud is in `tless_camera`, in metres; purple
points are the full target CAD at its labeled pose. They are not observed depth
samples or estimated poses. Do not merge that camera frame with the new
simulator's world frame without an explicit transform.

[simulation.json](simulation.json) is the live app graph, disabled by default:
GridTasks → Unbatch → serialized SimPickOne → Batch(6) → Summary. Its retained
surface template is copied with Save As. Opening/validation performs no motion.

Prepare a fresh fixture with the included mesh-capable ROS package and this
folder's `scene.json`; the preparation CLI resolves hashed `assets/*.stl`
relative to the scene and copies them into an owned overlay. Allocate domain
130 and a unique `opencv_bin_pick_` partition, as described in the
[parent simulation example](../bin_to_grid/README.md). Use the same runtime
profile/partition with its `run_project.py --project ... --execute-simulation`
runner or explicitly enable the app block. In-place reset remains disabled.

## Training and ground truth

The CAD is kept at its published size/origin, converting millimetres to metres.
The original mesh supplies camera appearance; an outward convex hull supplies
physics collision. MoveIt uses a separate conservative 40×40×46 mm oriented
bound. Mass, envelope inertia, material, layout and axial grasp frame are
authored simulation settings, not dataset physics or grasp labels.

The old filled-rectangle criterion correctly rejected the annular crown.
`prepare_scene.py` now derives expected surface samples from the upper 2 mm
CAD band at 1.5 mm pitch. The **same 60% support threshold** is applied against
measured depth points; training is fixed across all six picks. Runtime never
retrains or chooses parameters for a test image. The historical rejection is
retained in [rectangle-baseline-held.json](rectangle-baseline-held.json).
This is a taught top/grasp proposal, not an object-identity or general 6D matcher.

Only after proposing a candidate from the camera does the app read privileged
poses for unique object association, conservative collision setup, assistance
and evaluation. T-LESS declares continuous model-Z symmetry for this part;
yaw is unobservable. The recipe checks center position and uprightness without
claiming a yaw estimate.

The **original real source view** is scene 7, image 3, target index 2. Its
unmodified RGB, uint16 depth, masks, CameraInfo and BOP pose labels are retained
under `source/`. Projection of the model at the official pose agrees with the
published bounding box within **1.11 pixels**. This is a scale/frame consistency
check, not pose estimation accuracy. [source-review.json](source-review.json).
T-LESS provides pose ground truth; it supplies no ground-truth grasps.

## Native results

### Full shifted grid with wall-aligned yaw

The [six-cell project](shifted_wall_yaw_project.json) inspects first-return depth in the original
shifted stack arrangement and places the parts into a 2 × 3 grid. It includes
**Try wall-aligned yaw** for the round taught part. The saved simulation is
disabled.

The [recorded six-cell review](shifted_wall_yaw_review.json) opens on cell
**5**. Use **Flyaround** for the pick path and
**Final grid and measured placement error** for the released parts.

The simulation released 6 parts with a maximum grid error of **1.079 mm**.
Cell 5 retried part_01 at **90.0°** after its original approach stopped at **96.4%**. The retry reached **100%** before arm motion.
Final observation confirmed an empty bin, a stationary arm and no attached parts.
Camera-guided picks removed the upper part before its lower mate in 3 completed stacks.

[Native receipt](shifted-wall-yaw-acceptance.json) · [Final overhead overlay](assets/shifted-wall-yaw-grid/final-placement.png)

### Turn the jaws parallel to the bin wall

The [wall-aligned yaw project](wall_aligned_yaw_project.json) targets the last
round T-LESS part beside the bin wall. Its [scene](scene_wall_aligned_yaw.json)
recreates the recorded final-cell part arrangement. **Try wall-aligned yaw**
uses one ranked trial to turn the jaws parallel to the wall after the first
approach is rejected and the trial state is restored. The saved project
runs disabled.

In the [native one-pick review](wall_aligned_yaw_review.json), the original
**44.9°** yaw reached **96.4%** in the approach preview. The **90.0°** yaw
reached **100%** with 44 sampled validity checks before any arm movement.
Both trials used the same measured pick position and jaw opening. The part
was released within **0.957 mm** of its grid target. **Flyaround** shows
the executed path, and the Motion summary identifies both trials.

The [gripper-to-wall comparison](assets/wall-aligned-yaw/wall-clearance.png)
shows the commanded endpoint geometry. In the archived hold, the original
body footprint extends **8.2 mm** over the inside wall. The wall-aligned
footprint has **22.0 mm** of lateral clearance for the gripper body.
[Native receipt](assets/wall-aligned-yaw/wall-yaw-acceptance.json).

### Separate merged surfaces by height

[The shifted height-band project](shifted_height_band_project.json) inspects
first-return depth in a shifted bin of stacked T-LESS meshes. The goal is to
recover still-visible grasp candidates when a part and a larger surface are
merged by XY connectivity. **Split merged tops** retries oversized rejected
components around supported height peaks. Candidate dimensions, support and
flatness still use the normal acceptance checks. Ranked grasp screening and
approach prechecks are enabled. The saved simulation is disabled.

[Compare the detector output](assets/shifted-height-band/held-capture-dev56.png)
on the previous held frame. The cyan ring marks the recovered part. The
original candidate remains visible as green support. Across the same 14
recorded frames, dev56 recovered four additional matches and retained every
standard candidate. [Qualification receipt](assets/shifted-height-band/qualification.json).

Open [the recorded native run](shifted_height_band_review.json) to review the
new six-cell attempt. The **Flyaround** opens on cell 6. Select **Cell 1–6**
to inspect approaches, placements and the held pick. Five parts were
placed and released, with a maximum final grid error of **1.130 mm**.
The remaining part reached **96.4%** of its Cartesian approach preview.
The app restored collision permissions and jaw opening and held with zero
arm moves for that cell. The six fresh captures supplied standard candidates.
The recovery comparison above uses the prior held frame.
[Native receipt](shifted-height-band-acceptance.json).

### Six-cell run with ranked fallback

Open [the six-cell review](shifted_alternate_grid_review.json) to inspect
candidate detection and approach planning on the unchanged shifted scene.
Choose **Cell 1–6** to inspect the recorded outcome. The review opens on
cell 4. **Flyaround** shows the held pick in the observed scene, and the
ranked decisions, camera, and readiness images explain why the grid stopped.

The simulation placed and released three parts, with a maximum final grid
error of **1.040 mm**. In cell 4 the sole admitted candidate, `part_01`,
reached **96.4%** of its approach in the preview. The app restored the
collision permissions and jaw opening, then held with zero arm moves for
that cell. Cells 5 and 6 were skipped. An earlier run placed two parts and
held before moving in cell 3 when the fresh-camera wait expired.

The [held-frame comparison](assets/shifted-ranked-grid/height-band-replay.png)
shows a second visible part, `part_06`. The recorded detector rejected an
oversized component spanning 35.3 × 85.7 mm. A recorded-depth replay separated
returns by height and recovered the second candidate with **0.976 mm** center
error, using the same shape and support checks. Across 14 captured frames
this recovered four matches and preserved all baseline matches. The recovered
candidate was evaluated on saved depth. See the
[run receipt](shifted-alternate-grid-acceptance.json) and
[detection study](assets/shifted-ranked-grid/height-band-study.json).

### Ranked alternate after an incomplete approach

Open [shifted_alternate_review.json](shifted_alternate_review.json) for the
one-pick native control. The first camera candidate, `part_04`, retained
its original pregrasp while its test approach endpoint was deliberately
placed below the bin floor. MoveIt returned **50%** of the approach. The
app restored the original collision matrix and jaw opening, verified the
stationary arm and fresh object poses, and then selected `part_02` at rank 2.
The alternate was placed and released with **1.024 mm** final position error.
All seven arm actions belonged to that selected pick and its park move.

The **Motion summary** shows the two candidate decisions. In **Flyaround**,
the planned and measured tool paths belong to the second candidate.
[Receipt and results](shifted-alternate-acceptance.json).

The [six-cell alternate workflow](shifted_alternate_project.json) uses the
same shifted fixture and saved CAD template, with **Try next on approach
rejection** enabled. Its saved simulation is disabled. The deliberately
blocked waypoint belongs to the recorded control. The six-cell graph takes
all candidate targets directly from the camera workflow.

### Repeat with the Cartesian approach precheck

Open [shifted_precheck_review.json](shifted_precheck_review.json) to inspect
cell 4, the final attempted cell. The **Motion review image** identifies the
failed preview. The companion images show all six cell outcomes and compare
the final camera captures from the two shifted runs.

| Run | Placed | Approach for part_01 | Camera evidence after the hold |
| --- | --- | --- | --- |
| Earlier shifted run | 5 of 6 | Cell 6 pregrasp moved. MoveIt returned 96.6% of the approach. | All 186 prior support pixels returned a nearer surface. |
| Precheck repeat | 3 of 6 | Cell 4 preview returned 96.4%. The app held before any arm move for that cell. | All 186 prior support pixels retained their depth. |

The same CAD template, fixture geometry and detector parameters were used.
The pick order differed between the two native episodes. In the repeat,
all three successful previews were followed by fresh approach plans from
measured joint feedback. The simulator executed 18 arm moves with 1,679
sampled checks. The previews added 131 sampled checks and took 0.07–0.67 s
each for the three completed cells. The greatest final grid error was
1.031 mm. Cells 5 and 6 were skipped after the hold.

[The precheck live graph](shifted_precheck_project.json) is disabled by default.
It uses the same [shifted scene](scene_shifted.json) with backend 0.1.3, whose
bounded observation wait handles transient readiness drops without changing
feedback freshness limits. See [the recorded comparison](shifted-precheck-acceptance.json).

### Shifted stacks with ranked pregrasp

Open [shifted_ranked_review.json](shifted_ranked_review.json) to inspect a second
native run. It starts on **Cell 6**, with Flyaround showing the pregrasp motion
and **Motion review image** showing the approach hold. Cells 1–5 show the
completed picks. Use **Last part before and after pregrasp** to compare the
camera views. The outline marks the last part's prior footprint.

The shifted fixture moves and rotates the three stacks while retaining the
original CAD, detector template, camera and support settings. The overhead
camera proposed all three upper parts in the first capture. Each lower part was
first proposed after its corresponding upper part was removed. Five parts
settled and released into the grid, with maximum independent position error
of **1.1361 mm**. The episode executed **31 arm moves** with **2,826 sampled
post-retiming checks**.

On the last part, the ranked pregrasp and its move completed. The straight-line
approach planner returned about **96.6%** of the required path and the app held
before executing it or requesting attachment. Independent simulator pose
feedback confirmed the sixth part stayed in the bin. Every one of the 186
previously depth-supported pixels in its footprint returned a nearer surface
in the post-hold image with the arm over the part. A capture with zero visible
candidates therefore cannot confirm an empty bin from that arm position.

The [shifted live graph](shifted_ranked_project.json) starts disabled. For a
native replay, prepare a fresh overlay with [scene_shifted.json](scene_shifted.json)
and use the same allocated runtime and simulation runner described above.
[Acceptance](shifted-ranked-acceptance.json) preserves the planning error,
camera-proposal order and paired receipt counts.

### Original stacked fixture

![Isometric recorded replay](isometric.gif)

The isometric animation reconstructs recorded joint feedback and assisted part
transfers at 2× arm speed, with planning waits shortened. It is a replay, not
a new simulator run. [Replay provenance](isometric-replay.json).

- **6/6 placements**, **37 successful arm actions**, six observed releases.
- Camera-derived center error: maximum **1.261 mm**, against fresh simulator poses.
- Final placement error: maximum **1.048 mm**, against configured grid centers.
- Final audit: all detached, no MoveIt attachments, no remaining bin candidates.
- Original first-return source candidate counts: **3/3/3/3/2/1** as lower parts appear.
- Additional post-retiming checks sampled **2,775 whole-robot states**; these
  finite samples are not a continuous collision certificate.

[acceptance.json](acceptance.json), [final-evaluation.json](final-evaluation.json)
and per-cell archives retain the evidence. Original float32 depth is stored
losslessly in each `source-depths.npz` (`before`/`after` keys); source PNGs,
calibration, capture IDs and correlated motion/attachment receipts are retained.
The initial arm was already at the observation pose after earlier zero-pick
holds; the six mesh parts had not moved. Those holds are not successful picks.

The grasp is acknowledged, pose-gated **fixed-joint assistance**. Friction grasp,
arbitrary clutter and physical robot accuracy remain unqualified. This is a
new simulator scene using dataset geometry, not a replay of the original
dataset's physical scene or a published grasp benchmark score.

## Maintainers

The OpenCVDataflowGUI project maintainers.

## Contributing

Preserve original bytes/hashes, ground-truth/perception separation, fixed
training, symmetry semantics, uncertain-outcome holds and native cloud review.

## License

Code MIT; T-LESS assets and derivatives **CC BY 4.0** with author attribution.
Robot rendering retains BSD-3-Clause. See [ATTRIBUTION.md](ATTRIBUTION.md) and
the included UR description notice. [sha256.json](sha256.json) pins the example.
