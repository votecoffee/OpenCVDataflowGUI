# SimplePatternMatch examples

Open a project below with **File → Open**, then use **Run once**. The app loads
the required Simple Plugin automatically. Each listed folder contains runnable
project JSON files directly; testing and development material is in `dev`.

| Example folder | Start here |
| --- | --- |
| [asymmetric_brackets](<asymmetric_brackets/README.md>) | [project.json](<asymmetric_brackets/project.json>) |
| [layered_part_views](<layered_part_views/README.md>) | [Learned parallax](<layered_part_views/parallax_project.json>) · [Pitch and yaw](<layered_part_views/pitch_yaw_project.json>) · [Capture coverage](<layered_part_views/capture_coverage_project.json>) · [Captured views](<layered_part_views/project.json>) · [Intermediate views](<layered_part_views/intermediate_project.json>) |
| [Inspect PCB component U2](<pcb_component_inspection/README.md>) | [project.json](<pcb_component_inspection/project.json>) |
| [Register a PCB to its datum](<visa_pcb2/README.md>) | [project.json](<visa_pcb2/project.json>) |

Use the block's Configuration popup to inspect or edit retained training. In
`training`, prefer a `*_trained.json` project when you want the finished staged setup.

## Review a completed match

Open [Register a PCB to its datum](visa_pcb2/project.json), [Wired recipe](asymmetric_brackets/wired_recipe.json),
or [Learned parallax](layered_part_views/parallax_project.json). In the **Debug**
run profile, click **Run once**, select the matching block, and open **Review
completed pattern match…** in **Results**.

Click **Pin as reference**, then **Run once** to advance to the next image.
The review stays on the reference capture until you click **Capture latest
completed run**. Select a fit on each side to compare their poses and scores.
In the parallax project, the blank second frame has zero accepted fits, so the
comparison leaves its fit and fit deltas empty.

The review uses the completed run's saved fits, inputs and recipe. Export a
review for the consumed pixels and fit evidence, or export the comparison for
both captured tickets and the selected measurements.

[Detailed setup, sources and limitations](dev/README.md) ·
[Development and verification files](dev/)
