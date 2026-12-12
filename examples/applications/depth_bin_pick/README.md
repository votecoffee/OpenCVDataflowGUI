# Depth-assisted bin picking

Open [depth_bin_pick.json](depth_bin_pick.json) and choose **Run All**. The
project replays one WISDOM-Real tote with three target maps. Each run joins the
original axial depth, registered color, and target labels by ticket before
passing the capture to the bundled SimpleBinPicking planner.

| Target map | Expected outcome |
| --- | --- |
| All visible instances | Ten eligible contacts. Instance 6 ranks first at 61.3 mm above the taught floor. |
| Obstructed instance 8 only | Forty-six proposals evaluated, with no eligible contact. Three candidate sweeps contain observed collisions. No tool-center-point or pregrasp pose is emitted. |
| Empty target map | Zero proposals and no pose. The scene depth is still intact. |

Open the filmstrip images for the camera overlays, or select **Review
depth-assisted bin picks** and open **Flyaround** for the measured point cloud
and planned contacts. Inspect the `report` output for candidate reasons and
observed versus unknown clearance evidence. Use **Results → Validation image
sets → Depth-assisted contact controls** to score the expected verdicts and hold
reason.

The same 16 mm suction recipe, metric depth, calibration and camera view are
used in all three cases. Changing the target map restricts where contacts can
be proposed. Other visible surfaces still contribute to clearance tests.
[Image sources and calibration provenance](SOURCES.md).

## Use the graph with another capture

- The included [ToolBlock template](toolblocks/depth_bin_pick.toolblock.json)
  opens without a taught recipe. Import it into your project, then use the inner
  **Plan suction contacts** block to teach or import your sealed recipe.
  To reuse the example's configured recipe and settings, use **Save As** on the
  runnable project. A complete folder copy carries the fixed replay inputs too.
- Connect registered `depth`, `instances`, and `image` in the same pixel grid.
  Give all three the same capture ticket. This graph takes the ticket from the
  target-map source and passes it to the two other file sources. The join
  buffers unmatched arrivals, up to eight pending tickets. The planner runs
  only when all three inputs share a ticket.
- Use an integer instance map with positive target IDs and zero for excluded
  pixels. The sealed recipe supplies camera intrinsics, bin geometry, depth
  scale, and tooling dimensions. The saved app promotes the `ranking`,
  `sampling`, and `render_graphics` controls.
- Wire `report` to **Final ticket judgment** to record a result even when no
  pose is available. The `picks` list, optional `tcp` and `pregrasp` outputs,
  and Flyaround are for offline review here.

The recorded example verifies sampled contact and clearance against measured
depth. WISDOM has no grasp-outcome labels for this capture. Robot motion,
physical suction performance, and production clearance qualification remain
separate.

Run `build_example.py` to regenerate the project from the existing WISDOM
assets in the checkout. The saved application folder contains its own inputs
and sealed recipe and can be moved as a unit.
