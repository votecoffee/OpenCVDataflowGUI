# Compare seeded region growing on MRI

Open [mri_region_growing.json](mri_region_growing.json) and run once in Debug or
Balanced. Double-click the filmstrip result to inspect the three highlighted
regions on the same MRI slice. The panels are in the order shown below.

All three blocks start at the same native physical point `[-19, -38, 12]`,
which maps to voxel XYZ `[18, 37, 11]` in case 001. Inspect each block's
`info` and its paired **vs label 1** block's `metrics` output.

| Panel | Growth method and settings | Grown voxels | Voxels shared with label 1 | Dice |
| --- | --- | ---: | ---: | ---: |
| Left | Connected threshold, 40–44, face neighbors | 221 | 208 | 0.269 |
| Middle | Neighborhood connected, 35–52, one-voxel radius | 49 | 49 | 0.071 |
| Right | Confidence connected, multiplier 1.5, two re-estimations, one-voxel initial radius | 1,545 | 329 | 0.229 |

Expert label 1 contains 1,324 voxels and is wired only to the measurement blocks.
The neighborhood branch reaches a small core. The confidence branch reaches more
of the label and also includes substantial surrounding tissue. Try changing
**Multiplier** or **Iterations** and compare both the mask and Dice. These
numbers describe the saved settings on one case.
[Seed formats and growth settings](../../../docs/simpleitk.md#grow-medical-regions-from-seed-points).

This project follows the scalar workflow in [SimpleITK Notebooks 30, Segmentation: Region Growing](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/Python/30_Segmentation_Region_Growing.ipynb)
(Apache-2.0). MRI and expert labels are from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the MSD contributors
(CC BY-SA 4.0). [Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
