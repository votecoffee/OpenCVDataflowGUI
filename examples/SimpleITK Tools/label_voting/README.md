# Fuse MRI label maps

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. Three resampling blocks deliberately shift the expert labels
along different physical axes while producing the same output grid.
The voting block requires two of the three maps to agree at a voxel.
It assigns undecided voxels label zero and records them separately.

| Measure | Value |
| --- | ---: |
| Voxels with any disagreement | 2,166 |
| Voxels without a majority | 66 |
| Label 1 Dice for the X-shifted map | 0.806 |
| Label 1 Dice for the fused map | 0.833 |

Open the two review blocks to see fused label 1 and disagreement on the
same MRI slice. The original annotation goes to the overlap checks. To
inspect what happens when ties are resolved, switch to **Plurality** and
set **Tie break** to **Input order**.
[Label voting settings](../../../docs/simpleitk.md#fuse-medical-labels-by-voting).

The original MRI and expert labels are from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the MSD
contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
