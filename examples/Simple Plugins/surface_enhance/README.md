# SimpleSurfaceEnhance examples

Open a project below with **File → Open**, then use **Run once**. The app loads
the required Simple Plugin automatically. Each listed folder contains runnable
project JSON files directly; testing and development material is in `dev`.
For a load or version message, see
[launcher troubleshooting](../README.md#if-a-project-reports-a-missing-plugin-or-invalid-ports).

| Example folder | Start here |
| --- | --- |
| [anchored_relief](<anchored_relief/README.md>) | [complete.json](<anchored_relief/complete.json>) · [Martine sphere](<anchored_relief/martine.json>) |
| [light_sensitivity](<light_sensitivity/README.md>) | [local_bias.json](<light_sensitivity/local_bias.json>) · [Martine sphere](<light_sensitivity/martine.json>) |
| [point_sensitivity](<point_sensitivity/README.md>) | [local_bias.json](<point_sensitivity/local_bias.json>) · [Martine sphere](<point_sensitivity/martine.json>) |
| [inspection](<inspection/README.md>) | [analytic_clean.json](<inspection/analytic_clean.json>) |
| [training](<training/README.md>) | [analytic_clean_trained.json](<training/analytic_clean_trained.json>), [connected_material_trained.json](<training/connected_material_trained.json>) |

The analytic and concrete-material lighting stacks are rendered controls,
including the CC0 concrete texture. They are not acquired camera measurements.

Use the block's Configuration popup to inspect or edit retained training. In
`training`, prefer a `*_trained.json` project when you want the finished staged setup.

[Detailed setup, sources and limitations](dev/README.md) ·
[Historical verification files](dev/)
