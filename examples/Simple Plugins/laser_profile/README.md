# SimpleLaserProfile examples

Open a project below with **File → Open**, then use **Run once**. The app loads
the required Simple Plugin automatically. Each listed folder contains runnable
project JSON files directly; testing and development material is in `dev`.

| Example folder | Start here |
| --- | --- |
| [guided_curve](<guided_curve/README.md>) | [project.json](<guided_curve/project.json>) |
| [depth_sensitivity](<depth_sensitivity/README.md>) | [shallow.json](<depth_sensitivity/shallow.json>) · [depth_boundary.json](<depth_sensitivity/depth_boundary.json>) |
| [parallel_replay](<parallel_replay/README.md>) | [complete.json](<parallel_replay/project.json>) · [partial.json](<parallel_replay/partial.json>) |
| [inspection](<inspection/README.md>) | [Real WLI fitted stripes](<inspection/real_wli1.json>) · [Calibrated multiple lines](<inspection/calibrated_multiline.json>) |
| [wheelset_centerlines](<wheelset_centerlines/README.md>) | [project.json](<wheelset_centerlines/project.json>) · Compare fitted stripes with real WLI-Set centerline masks |
| [training](<training/README.md>) | [calibrated_step_trained.json](<training/calibrated_step_trained.json>), [calibrated_unavailable_trained.json](<training/calibrated_unavailable_trained.json>) |

The real WLI projects fit multiple visible stripes across each image in pixel
coordinates. The generated calibrated cases also produce metric geometry and
preserve missing observations.

Use the block's Configuration popup to inspect or edit retained training. In
`training`, prefer a `*_trained.json` project when you want the finished staged setup.

[Detailed setup, sources and limitations](dev/README.md) ·
[Development and verification files](dev/)
