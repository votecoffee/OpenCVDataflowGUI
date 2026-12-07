# Measure two expert MRI labels

Open [hippocampus_001.json](hippocampus_001.json), run once in Debug, and
inspect **Measurements** on **Measure both expert labels**.

| Expert label | Voxel count | Physical centroid XYZ | Mean raw intensity |
| --- | ---: | --- | ---: |
| 1, anterior hippocampus | 1,324 | `[-18.92, -37.64, 12.04]` | 49.91 |
| 2, posterior hippocampus | 1,624 | `[-15.44, -20.17, 19.43]` | 52.58 |

The report includes physical volumes, surface estimates, principal axes,
oriented boxes, intensity dispersion and the approximate histogram median.
The separate centroid block selects label 1 and feeds its physical center
directly into **Review MRI through the measured centroid**. Open its preview
or click **Review linked volume slices…** to inspect the measured location.
[Block settings and units](../../../docs/simpleitk.md#measure-label-shape-and-intensity).

The MRI and expert labels come from Medical Segmentation Decathlon Task04
Hippocampus, Vanderbilt University Medical Center and the MSD contributors,
under CC BY-SA 4.0.
[Dataset attribution and exact source hashes](../assets/msd_hippocampus/README.md).
