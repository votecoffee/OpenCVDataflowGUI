# Compare MRI label boundaries after a known shift

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. Compare the expert and shifted label overlays, then open
**Measurements** on **Measure both boundary shifts**.

The graph translates the expert labels by two X voxels. It uses
nearest-neighbor resampling onto the original MRI grid. Neither label
crosses the image edge, so the physical volume error is zero for both.

| Expert label | Dice | Hausdorff | HD95 | Mean surface distance |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.806 | 2.0 | 2.0 | 0.712 |
| 2 | 0.764 | 2.0 | 2.0 | 0.781 |

Distances use the source grid's physical units. The example passes with a
maximum Hausdorff distance of 2.0. Lower it to 1.5 to see both labels fail
while their measurements remain available.
[Metric definitions and missing-label behavior](../../../docs/simpleitk.md#compare-medical-label-boundaries).

The original MRI and expert labels come from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the MSD
contributors, under CC BY-SA 4.0.
[Dataset attribution and exact source hashes](../assets/msd_hippocampus/README.md).
