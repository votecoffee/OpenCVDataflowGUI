# Simple3DMeasure examples

Open a project below with **File → Open**, then use **Run once**. The app loads
the required Simple Plugin automatically. Each listed folder contains runnable
project JSON files directly; testing and development material is in `dev`.

| Example folder | Start here |
| --- | --- |
| [circle_diameter](<circle_diameter/README.md>) | [tilted_rim.json](<circle_diameter/tilted_rim.json>) |
| [circle_spacing](<circle_spacing/README.md>) | [tilted rims](<circle_spacing/tilted_rims.json>) · [NIST pair](<circle_spacing/project.json>) |
| [generated_good](<generated_good/README.md>) | [project.json](<generated_good/project.json>) |
| [height_map_raster](<height_map_raster/README.md>) | [complete.json](<height_map_raster/complete.json>) · [T-LESS scan and fitted datum](<height_map_raster/project.json>) |
| [height_map_volume](<height_map_volume/README.md>) | [complete.json](<height_map_volume/project.json>) |
| [inspection](<inspection/README.md>) | [good.json](<inspection/good.json>) |
| [missing_line_target](<missing_line_target/README.md>) | [project.json](<missing_line_target/project.json>) |
| [tless_flatness](<tless_flatness/README.md>) | [project.json](<tless_flatness/project.json>) |
| [tless_line](<tless_line/README.md>) | [project.json](<tless_line/project.json>) |
| [tless_plane](<tless_plane/README.md>) | [project.json](<tless_plane/project.json>) |
| [training](<training/README.md>) | [missing.json](<training/missing.json>) |

Use the block's Configuration popup to inspect or edit retained training. In
`training`, prefer a `*_trained.json` project when you want the finished staged setup.

## Review a completed measurement

Open the [known step](inspection/good.json), [raised feature](inspection/raised.json),
or [missing surface](inspection/missing.json). Run once in **Debug**, select
**Simple3DMeasure**, and open **Review completed 3D measurements…** in **Results**.

Select a measurement to see its recorded value, units, limits and status. The
raised patch fails the surface-range limit. The missing surface leaves
height, angle and range unavailable while the datum probe retains its value.
Select one region in **Recorded fit residuals** for its histogram and tails.
**Preview measurement limits…** evaluates proposed limits against the frozen
value. The applied recipe and completed result stay intact.

The [T-LESS frame 13](inspection/project.json) and [frame 24](inspection/real24.json)
projects use their supplied annotation fixtures and the same measurement
recipe. When the same block processes a series of captures, use **Pin
comparison reference** and **Capture trend…**, then **Capture latest
completed run** after each run. The comparison pairs measurements by name
in the same recipe and measurement frame.

**Export frozen review…** saves the executed recipe, consumed cloud, fixture,
and full residual arrays. The [graphics-off example](inspection/graphics_off.json)
can still draw review views from the frozen fit. It keeps the original
runtime graphics outputs absent.

[Detailed setup, sources and limitations](dev/README.md) ·
[Development and verification files](dev/)
