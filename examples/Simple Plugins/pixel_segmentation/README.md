# SimpleSegmentation examples

Open a project below with **File → Open**, then use **Run once**. The app loads
the required Simple Plugin automatically. Each listed folder contains runnable
project JSON files directly; testing and development material is in `dev`.

| Example folder | Start here |
| --- | --- |
| [armbench_tote](<armbench_tote/README.md>) | [project.json](<armbench_tote/project.json>) |
| [brick_mortar](<brick_mortar/README.md>) | [project.json](<brick_mortar/project.json>) |
| [cup_rim](<cup_rim/README.md>) | [project.json](<cup_rim/project.json>) |
| [pcb_laminate](<pcb_laminate/README.md>) | [project.json](<pcb_laminate/project.json>) |

Use the block's Configuration popup to inspect or edit retained training. In
`training`, prefer a `*_trained.json` project when you want the finished staged setup.

## Review a completed segmentation

Open [ARMBench tote](armbench_tote/project.json) or
[PCB laminate](pcb_laminate/project.json). In the **Debug** run profile,
click **Run once**, select the segmentation block, and open **Review
completed segmentation…** in **Results**.

Choose a part or region, then use **Inspected coverage** and **Forest vote
fractions** to inspect the result. In the tote project, the first photo
has foreground and the second is empty. Both observe 183,848 pixels.
The [unobserved control](dev/completed_runtime/unobserved/project.json)
has zero observed pixels and its foreground fraction is unavailable.

Click **Pin as reference**, run the next image, then click **Capture latest
completed run** to compare. The comparison reports foreground change when
the recipe, source grid, and inspected coverage agree. Votes use a fixed
0–1 scale. The [heatmap-only case](dev/completed_runtime/heatmap_only/project.json)
retains votes for review. The [no-votes case](dev/completed_runtime/votes_unavailable/project.json)
keeps coverage and masks available with the vote view unavailable.

For the loaded tote, enable **Retain patch evidence** and run again in Debug.
**Preview cutoff and area…** applies temporary settings to the retained
sampled votes. The preview leaves the applied settings and completed result
intact. **Export frozen review…** saves the consumed input, inspected mask,
foreground mask, available scores, and executed assets.

[Detailed setup, sources and limitations](dev/README.md) ·
[Development and verification files](dev/)
