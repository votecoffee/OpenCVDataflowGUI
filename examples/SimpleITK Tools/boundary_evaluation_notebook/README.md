# Evaluate segmentation boundaries in physical units

These projects demonstrate the distance measurements in
[SimpleITK Notebook 34, Segmentation Evaluation](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/Python/34_Segmentation_Evaluation.ipynb)
(Apache-2.0).

## Measure the MRI contour

Open [mri_boundary_evaluation.json](mri_boundary_evaluation.json) and run once.
The filmstrip shows the Fast Marching seed region on the left and the evolved
contour on the right. The expert label feeds only the measurement blocks.
Inspect `measurements.items[0]` in **Measure boundary error · before evolution**
and **after evolution**.

| Metric | Before evolution | After evolution |
| --- | ---: | ---: |
| Dice overlap | 0.346 | 0.670 |
| Maximum surface distance (mm) | 7.810 | 4.690 |
| HD95, larger directed 95th percentile (mm) | 5.745 | 3.492 |
| Mean surface distance (mm) | 2.753 | 1.282 |
| Signed foreground volume error (mm³) | −1,041 | −187 |

These values describe the saved settings on one MRI case. The original
MRI and expert labels come from Medical Segmentation Decathlon Task04
Hippocampus, Vanderbilt University Medical Center and the MSD contributors
(CC BY-SA 4.0). [Dataset provenance](../assets/msd_hippocampus/README.md).

## Compare an annulus and a filled disk

Open [annulus_hausdorff.json](annulus_hausdorff.json). The filmstrip shows a
synthetic reference annulus on the left and its filled counterpart on the right.
They share the same outer radius. The source image uses 0.5 × 1.0 mm pixels.

**Measure both Hausdorff definitions** reports Dice **0.947**, Hausdorff
over all foreground voxels **3.000 mm**, and Hausdorff over boundary
samples **5.590 mm**. The inner boundary contributes the longer distance
to the disk's outer boundary. For a tolerance of 4 mm, choosing
**Voxel hausdorff** as the judgment mode accepts this pair and choosing
**Hausdorff** rejects it. [Block settings](../../../docs/simpleitk.md#compare-medical-label-boundaries).
