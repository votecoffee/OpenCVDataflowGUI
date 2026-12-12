# SimpleBinPicking examples

Use **graphics** for the native Flyaround point cloud and **overlay** in
Results for the current camera view of the suction plan. Yellow marks the
first-ranked cup, green the eligible alternatives, red the rejected contacts,
amber unknown evidence and magenta observed sweep collisions. Use the
packed-bin examples to see changes across recaptures, WISDOM to inspect an
obstructed target and NIST to compare suction tooling on real metal parts.
The [three-mode WISDOM comparisons](wisdom_clutter/README.md#find-a-high-contact-and-evaluate-more-parts)
show how the proposal budget affects the first pick and eligible alternatives.
The [floor-check pair](wisdom_clutter/README.md#check-the-floor-before-proposing-a-pick)
shows a normal pick and a hold on incompatible measured depth.
The dev63 release accelerated suction proposal preparation.
The existing WISDOM examples retain their reported contacts, floor holds,
camera overlays and Flyaround point clouds.
The [WISDOM holdout comparisons](wisdom_holdout/README.md) replay the
released splitter on two captures outside the development cohort and
include the results of the full 15-capture assessment.
The [WISDOM ranked alternatives](ranked_alternatives/README.md) show how
**Prefer distinct instances** can offer a different part earlier from
the same shortlist. Compare the numbered camera overlays and Flyaround.
The [WISDOM first-pass comparison](staged_part_coverage/README.md)
shows when asking for two eligible parts stops at the first-pass
budget and when it continues to find a second part.
The [WISDOM fallback rechecks](progressive_suction/README.md) compare
checking the two-part goal in batches with running the full fallback.
The [bin occupancy examples](bin_occupancy/README.md) show how to
distinguish observed empty, occupied and unknown from measured depth.
The [bin capture comparisons](bin_capture_change/README.md) show
lower, retained and unresolved depth on a previously observed part footprint.
The [six-pick unloading replay](targeted_grid_replay/README.md) pairs that
local comparison with whole-bin occupancy. Follow three two-high stacks
through the last placement and inspect the two results side by side.
The [planned footprint handoff](planned_pick_footprint/README.md) wires
the planner's selected instance into the same depth comparison. It includes
a real cluttered tote with an obstructed target and a generated stack.
The [ranked target handoff](ranked_pick_target/README.md) compares two
footprints from one completed plan. Use it when a caller chooses a fallback
rank and the depth check needs to follow that part.
The [ranked jaw handoff](jaw_ranked_target/README.md) uses the same selector
with CAD-taught parallel-jaw grasps and verifies the fallback through the
same sealed jaw recipe.
The [jaw pose diagnostics](jaw_pose_diagnostics/README.md) show why a pose
holds when some of its depth returns are missing. Use the per-part chart
with the colored pose-fit Flyaround.
The [two-view comparison](jaw_pose_views/README.md) checks whether an
alternate calibrated view supports a pose that held in the primary capture.
The [after-view check](bin_view_check/README.md) shows a recorded fixed-view
pick and a stationary target whose camera moved despite perfect floor agreement.
The [known moved-view comparisons](compare_moved_view/README.md) check the
old target against measured after rays. They cover lower, retained, occluded
and missing-depth outcomes.
Projected mode can also use an independently calibrated after sensor with
a different grid. Supply its rectified intrinsics and matching optical-frame
pose, with both depth inputs decoded into the taught metric units.
The [spatial floor checks](capture_floor_quadrants/README.md) show when
shared floor evidence is concentrated or an individual quadrant shifts.

Jaw projects also show a depth-grid **Result / overlay**. Start with the
[palm sweep collision](jaw_obstacle/README.md) or compare the
[clearance and pose hold controls](inspection/README.md).

To inspect one recorded alternative, open **Review completed bin-picking
evidence…**, select its row, and click **Camera overlay…**. The view follows
your selection. **Export candidate…** saves the image and checksum with
the recorded decision. In **Clearance witnesses…**, choose **Unknown sweep
queries** to see which retained queries have incomplete depth, a nearer
return, an ambiguous depth margin, or inadequate camera coverage. To
compare a second calibrated view of a stationary bin, pin the first jaw
completion, capture the second, and enable **Compare unknown rays from
the same stationary scene**. The comparison follows the selected
reference candidate to the matching instance and taught grasp. Open
**Camera rays…** to see newly verified and still unknown queries on the two
depth images, along with the current capture's measured collision markers.
For saved multi-view sweep replays, the SimpleBinPicking CLI's
`plot-sweep` command charts how many previously unresolved queries each
capture verifies and lists the measured collisions per view.
In a graph, add **SimpleBinPicking · Saved jaw sweep review** from
**Bin picking**. Give it a sealed jaw recipe with its SHA-256 and the
project-relative sweep request. It recomputes the report, coverage chart
and Flyaround cloud from the registered depth captures.
**Saved jaw batch review** evaluates the primary candidate set from a batch
sweep request and outputs a part-by-grasp matrix with candidate IDs.
Set **detail_candidate** to an ID to publish its collision witnesses, coverage
chart and Flyaround evidence from that batch.
For an already completed Debug run, open **Browse completed jaw batch…**
to filter by outcome and inspect a candidate's coverage or its retained
collision pixels and calibrated depth values. With graphics enabled,
**Witnesses** displays the recorded depth with the measured points marked.
Select a row to highlight its source pixel or use **Zoom to points** to
inspect the cluster.
**3D sweep…** shows the same witness in Flyaround with the modeled jaw
envelope and measured depth context from its capture. The yellow marker
follows the selected row.
The **Sweep regions** column lists every modeled region that contains the
point. Flyaround highlights those regions, including overlaps between
approach, closure, retraction, and palm clearance.
Use **All sweep regions** above the candidates to narrow the list and
the witness views to one region. Counts reflect candidates with retained
witnesses, and a candidate may appear under several regions.
**Capture sets** compares outcomes and verified sweep queries for every
recorded camera combination on the same fully reviewed candidates. Each
combination includes the primary view. The **capture_comparison** image
output shows the same chart for saved results.

Open a project below with **File → Open**, then use **Run once**. The app loads
the required Simple Plugin automatically. Each listed folder contains runnable
project JSON files directly; testing and development material is in `dev`.

| Example folder | Start here |
| --- | --- |
| [bin_to_grid](<bin_to_grid/README.md>) | [project.json](<bin_to_grid/project.json>) |
| [inspection](<inspection/README.md>) | [jaw_clear.json](<inspection/jaw_clear.json>) |
| [jaw_clear](<jaw_clear/README.md>) | [project.json](<jaw_clear/project.json>) |
| [jaw_obstacle](<jaw_obstacle/README.md>) | [project.json](<jaw_obstacle/project.json>) |
| [Compare suction cups on measured fastener piles](<nist_fastener_bin/README.md>) | [Screws with a 6 mm cup](<nist_fastener_bin/screws_compact.json>) · [Hex nuts with a 6 mm cup](<nist_fastener_bin/nuts_compact.json>) |
| [pregrasp_screen](<pregrasp_screen/README.md>) | [alternate_selected.json](<pregrasp_screen/alternate_selected.json>) |
| [Review recorded path and hold evidence](<recorded_grid/README.md>) | [Completed six-pick grid](<recorded_grid/completed_grid.json>) · [Observation-pose hold](<recorded_grid/observation_hold.json>) |
| [Unload a packed bin or pick one SKU](<packed_bin/README.md>) | [Clear packed bin](<packed_bin/clear_packed_bin.json>) · [Select housings](<packed_bin/pick_target_housings.json>) · [Missing depth](<packed_bin/hold_for_another_view.json>) |
| [suction_generated](<suction_generated/README.md>) | [project.json](<suction_generated/project.json>) |
| [suction_tless](<suction_tless/README.md>) | [project.json](<suction_tless/project.json>) |
| [tless_mesh_grid](<tless_mesh_grid/README.md>) | [project.json](<tless_mesh_grid/project.json>) |
| [training](<training/README.md>) | [jaw_clear_trained.json](<training/jaw_clear_trained.json>), [jaw_real13_trained.json](<training/jaw_real13_trained.json>) |
| [Pick selectively from a crowded real tote](<wisdom_clutter/README.md>) | [Highest eligible](<wisdom_clutter/clear_packed_tote.json>) · [Request a partly covered package](<wisdom_clutter/pick_covered_package.json>) · [Hold on an obstructed target](<wisdom_clutter/hold_occluded_target.json>) |
| [Compare candidate coverage across parts](<wisdom_clutter/README.md#compare-which-parts-get-evaluated>) | [Rank changes at the same budget](<wisdom_clutter/sampling_frame140.json>) · [More alternatives with the same first pick](<wisdom_clutter/sampling_frame300.json>) |

Use the block's Configuration popup to inspect or edit retained training. In
`training`, prefer a `*_trained.json` project when you want the finished staged setup.

[Detailed setup, sources and limitations](dev/README.md) ·
[Development and verification files](dev/)
