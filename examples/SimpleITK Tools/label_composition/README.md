# Compose MRI label maps

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug
or Balanced. The graph extracts the anterior and posterior hippocampus
as binary masks and assigns them label IDs 1 and 2.

| Composition | Foreground voxels | Overlap and conflict voxels |
| --- | ---: | ---: |
| Original masks | 2,948 | 0 |
| Posterior mask shifted toward the anterior region | 2,555 | 393 |

The first output reconstructs the original expert map voxel for voxel.
The shifted branch gives label 1 priority and reports all 393 conflicts.
Open **Overlay conflicting assignments** to see the 55 conflicted pixels
on native Z slice 14. Switch the shifted branch to **Fail** to see how
contested voxels are cleared and the outcome is flagged.
[Composition settings](../../../docs/simpleitk.md#compose-medical-label-maps-and-masks).

The MRI and expert labels are from Medical Segmentation Decathlon Task04
Hippocampus, Vanderbilt University Medical Center and the MSD contributors,
under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
