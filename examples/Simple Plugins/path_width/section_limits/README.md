# Width limits along sections of a path

Open a project, run it, and select **Review section widths**. The chart
shows the allowed width band by position and marks out-of-range measurements
in pink. Amber marks an assigned station with no available width.
Open **Edit width sections…** to see the retained intervals, units and
coverage requirement.

| Project | Expected evidence |
| --- | --- |
| [Nominal](nominal.json) | Both sections pass with distinct allowable width bands. |
| [Narrowed main section](narrow.json) | The base width tool accepts the existing broad limits. The narrower region fails the main section's minimum. |
| [Interrupted section](missing.json) | Missing widths reduce main-section coverage. |
| [Calibrated](physical.json) | The nominal profile passes in millimeters using the supplied calibration. |
| [Acquired weld](project.json) | Run three times to assess both halves of each existing camera frame under the original 100–160 px limits. |

The weld images are from *Weld bead images and masks* by Hyun Soo Kim
(Figshare version 1, 2024, archive 46550428). Original filenames and image
bytes are retained. The measurements use the existing trained recipe.
The project adds two inspection intervals using the prior demonstration
limit. The source dataset supplies no section quality verdict.
[Dataset](https://doi.org/10.6084/m9.figshare.25904014.v1) ·
[Upstream MIT license](LICENSE-data.txt).

The generated images and project configuration use the [MIT license](LICENSE).
