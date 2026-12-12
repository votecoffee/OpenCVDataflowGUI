# Check shared floor agreement by bin quadrant

These projects compare a raised target before removal with an after image showing a lower surface. Use **SimpleBinPicking · Compare bin captures** with **Minimum shared floor quadrants** enabled to require distributed, consistent floor evidence.

| Project | Expected result |
| --- | --- |
| [Spread of floor witnesses](shared_floor_spread.json) | Broad floor agreement passes. A second pair has **1,624** matching floor pixels in a single quadrant. It passes the pooled check and holds when three agreeing quadrants are required. [Broad floor chart](assets/wide_pass_floor.png) · [Concentrated floor chart](assets/patch_hold_floor.png) |
| [Localized floor shift](local_floor_shift.json) | The pooled 95th-percentile shift is **0 mm**, but one well-observed quadrant reaches **2 mm** and holds the lower-surface signal. [Local shift chart](assets/shift_hold_floor.png) |

Run once and open **floor_overlay**. Green shows consistent paired floor, red marks a shift beyond tolerance, and gray marks insufficient paired pixels. The chart uses the taught bin's XY axes. It displays the median signed after-minus-before height and the 95th percentile of absolute height changes. A quadrant needs one quarter of the global minimum paired count, rounded up.

The projects use generated planar depth in millimeters and the bundled **SimpleBinPicking dev79**. The **overlay** and **graphics** outputs still show target evidence and Flyaround. The **lower_surface** signal is absent when the check holds.

[Expected measurements](floor-quadrants-study.json) · [Project and asset digests](floor-quadrants-sha256.json)
