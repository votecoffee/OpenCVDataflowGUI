# Mask MRI intensities

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. Both blocks apply the same expert segmentation directly to the
original MRI. They use label 1 and fill excluded samples with zero.

The filmstrip shows inside and outside MRI intensities from left to right.

![Comparison of the two MRI results](comparison.png)

| Mask rule | Output keeps | Retained voxels |
| --- | --- | ---: |
| Equals | Original MRI intensity inside expert label 1 | 1,324 |
| Not equals | Original MRI intensity everywhere outside label 1 | 61,151 |

Compare the two raw intensity outputs on native slice Z = 14. Together
the masked images reproduce the original MRI pixel for pixel. Inspect
**Mask** on either block for the binary selection or choose label 2 and
run again to select the posterior region.
[Medical mask settings](../../../docs/simpleitk.md#apply-a-mask-to-medical-image-samples).

The original MRI and expert labels come from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the MSD
contributors, under CC BY-SA 4.0. The comparison image follows the same license.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
