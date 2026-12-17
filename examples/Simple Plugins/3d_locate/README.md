# Simple3DLocate examples

Open a project below with **File → Open**, then use **Run once**. The app loads
the required Simple Plugin automatically. Each listed folder contains runnable
project JSON files directly; testing and development material is in `dev`.

| Example folder | Start here |
| --- | --- |
| [cad_surface](<cad_surface/README.md>) | [project.json](<cad_surface/project.json>) |
| [generated_surface](<generated_surface/README.md>) | [project.json](<generated_surface/project.json>) |
| [tless_depth_verified](<tless_depth_verified/README.md>) | [project.json](<tless_depth_verified/project.json>) |
| [tless_match](<tless_match/README.md>) | [project.json](<tless_match/project.json>) |
| [tless_no_match](<tless_no_match/README.md>) | [project.json](<tless_no_match/project.json>) |

Use the block's Configuration popup to inspect or edit retained training. In
`training`, prefer a `*_trained.json` project when you want the finished staged setup.

## Review a completed 3D localization

Open [T-LESS match](tless_match/project.json) to see one accepted pose, or
[T-LESS no match](tless_no_match/project.json) to inspect a rejected
candidate on a real capture. Run once in **Debug**, select **Simple3DLocate**,
and open **Review completed 3D localization…** in **Results**.

Use the evidence selector to switch among accepted fits, rejected candidates,
and the exact consumed clouds. The no-match project supplies a separate
**depth_scene** with the original first returns. Flyaround shows the selected
cloud in its recorded units and frame. The
[empty-cloud control](dev/completed_runtime/empty_control/project.json)
demonstrates an insufficient-observation result with no pose.

For the T-LESS match, enable **Retain depth samples** and run again in Debug.
Capture the latest completion, select its accepted pose, and open
**Depth sample evidence…** to inspect the recorded projected pixels,
measured depth returns, and residuals. **Export samples…** keeps those arrays
with the selected pose and camera record.

With [Generated surface](generated_surface/project.json), pin the first
completion, run again, and click **Capture latest completed run**. Compare
the two frozen views using their linked orbit controls. **Export frozen
review…** keeps the exact executed recipe, the consumed point arrays, and
the selected display with the original pose and fit report.

[Detailed setup, sources and limitations](dev/README.md) ·
[Development and verification files](dev/)
