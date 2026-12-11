# Measure two expert MRI labels

Open [hippocampus_001.json](hippocampus_001.json), run once in Debug, and
inspect **Measurements** on **Measure both expert labels**.

| Expert label | Volume (mm³) | Surface estimate (mm²) | Centroid XYZ (mm) | Mean raw intensity |
| --- | ---: | ---: | --- | ---: |
| 1, anterior hippocampus | 1,324 | 718.91 | `[-18.92, -37.64, 12.04]` | 49.91 |
| 2, posterior hippocampus | 1,624 | 986.19 | `[-15.44, -20.17, 19.43]` | 52.58 |

The report includes physical volumes, surface estimates, principal axes,
oriented boxes, intensity dispersion and the approximate histogram median.
Each centroid drives its own MRI review plane and a cyan marker. Open the
filmstrip to see label 1 on the left and label 2 on the right. In Debug,
open **Review linked volume slices…** from either review block to browse
around the measured position.

![MRI slices centered at the anterior and posterior centroids](centroid-comparison.png)

[Block settings and units](../../../docs/simpleitk.md#measure-label-shape-and-intensity).

The MRI and expert labels come from Medical Segmentation Decathlon Task04
Hippocampus, Vanderbilt University Medical Center and the MSD contributors,
under CC BY-SA 4.0. The rendered comparison follows the same license.
[Dataset attribution and exact source hashes](../assets/msd_hippocampus/README.md).
