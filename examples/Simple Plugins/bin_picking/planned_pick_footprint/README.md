# Check the footprint of a planned suction pick

The examples inspect the selected part's measured foreground on the before-depth grid. They use the optional **target_mask** from SimpleBinPicking instead of a separately drawn region.

| Project | What to inspect |
| --- | --- |
| [Real tote with an eligible and an obstructed target](wisdom_selected_or_held.json) | Permitting all labeled parts selects instance 6. Replaying the same WISDOM frame gives retained height on all **7,724** target pixels. Restricting the plan to obstructed instance 8 leaves the comparison inactive. [Retained height](assets/wisdom_retained_height.png) · [Obstructed target](assets/wisdom_obstructed.png) |
| [Generated stacked-part comparison](expose_lower_part.json) | The top of instance 1 is replaced by the lower part's measured surface. All **7,920** target pixels show lower depth. The adjacent part and the exposed lower part keep the bin occupied. [Camera results](assets/stack_comparison.png) |

Run once. Inspect the planner's **target_mask** and open the comparison's **overlay** or **graphics** in Flyaround. Teal marks lower returns and blue marks retained height. The planner version is **SimpleBinPicking dev75**. The examples run from local files. The WISDOM image is a real recorded camera frame. The after-pick change is demonstrated with generated depth.

For a new graph, expose the planner's **target_mask** and connect its **report** to **pick_report**. The comparison verifies both values against the original before frame. The two checks describe observed surfaces and occupancy.

[Dataset attribution](ATTRIBUTION.md) · [Expected results and source identities](footprint-study.json) · [Project and asset checksums](footprint-sha256.json)
