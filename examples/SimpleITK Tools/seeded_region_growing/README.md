# Grow regions from one MRI seed

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. Three blocks use the same physical seed, corresponding to native
voxel `[18, 37, 11]`. Compare the outputs and each block's **Info**.

| Method | Key settings | Grown voxels |
| --- | --- | ---: |
| Connected threshold | Inclusive intensity 40–44, face connectivity | 221 |
| Neighborhood connected | Inclusive intensity 35–52, radius one voxel | 49 |
| Confidence connected | Multiplier 1.5, two re-estimations | 1,545 |

**Review narrow-band growth on the MRI** shows the first region in amber.
The expert label is used for overlap measurement. The first region has
Dice **0.269** against the 1,324-voxel expert label 1. Change the seed or
intensity settings to see how the region changes.
[Seed formats and growth settings](../../../docs/simpleitk.md#grow-medical-regions-from-seed-points).

The original MRI and expert labels come from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the MSD
contributors, under CC BY-SA 4.0.
[Dataset attribution and exact source hashes](../assets/msd_hippocampus/README.md).
