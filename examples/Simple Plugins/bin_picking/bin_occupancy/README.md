# Inspect whether a bin is empty

These projects use **SimpleBinPicking · Bin occupancy** to assess the contents of a taught bin from the current depth image. Open the **graphics** thumbnail in Flyaround or the **overlay** in Results. The **report** shows the tested floor coverage and the reason for the current state.

| Project | What to inspect |
| --- | --- |
| [Measured bin with no eligible pick](occupied_no_pick.json) · [Camera comparison](assets/occupied_no_pick.png) | WISDOM frame 189 contains five publisher-labeled objects. The occupancy block measures 85,570 foreground pixels and reports **occupied**. The suction planner finds zero eligible contacts with its taught setup. |
| [Complete and missing floor controls](empty_vs_missing_floor.json) · [Camera comparison](assets/empty_vs_missing.png) | Both generated inputs have zero foreground pixels. The complete floor reaches 100% verification and reports **observed empty**. The missing-depth patch reduces verification to 85.6% and reports **unknown**. |

Teal shows verified floor, blue shows measured foreground, amber marks missing depth and red marks measured floor disagreement. The Flyaround cloud contains measured 3D returns. The camera overlay also shows pixels with missing returns.

The **empty** output is true for observed empty, false for occupied and absent for unknown. The report describes the current sensor view within the taught volume and minimum pick height. Browse the **state** port for the three-way result.

[Data attribution](ATTRIBUTION.md) · [Publisher source identity](publisher-source-identity.json) · [Expected results](occupancy-study.json) · [Project and asset hashes](occupancy-sha256.json)
