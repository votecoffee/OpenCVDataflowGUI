# Compare before and after bin depth

Run either project to compare a fixed camera view before and after a change. In the report, **target pixels** are previously measured foreground in the taught volume. Common verified floor pixels measure depth agreement. The block classifies each target ray using the current measured return.

| Project | What to inspect |
| --- | --- |
| [Recorded final pick](recorded_final_pick.json) · [Before and after overlay](assets/recorded_change.png) | Recorded RGB-D from cell 6 of the T-LESS mesh simulation. The after image shows a lower surface on all 622 target pixels. The comparison uses 49,146 shared floor pixels. The left image shows the original part footprint. |
| [Generated depth controls](compare_control_views.json) · [Camera comparison](assets/control_changes.png) | All branches start with the same raised target. The after frames reveal lower floor, retain the original height, or lose all depth at the target. The missing-depth branch reports **unknown** and its **lower_surface** signal is absent. |

Open **overlay** in Results or **graphics** in Flyaround. Teal marks measured lower surfaces, blue marks retained height, pink marks nearer surfaces, and amber marks unresolved target pixels. The point cloud displays measured after-capture returns. The overlay also includes target pixels with no after return.

The block expects an unchanged calibrated camera view. An optional target mask limits the comparison to a chosen part footprint. The lower-surface flag describes measured height evidence. A lower surface can be the floor or another part underneath. The projects use saved depth files. The recorded simulation outcome is documented separately alongside the source hashes.

[Data attribution](ATTRIBUTION.md) · [Measurements and original input hashes](capture-change-study.json) · [Project and asset checksums](capture-change-sha256.json)
