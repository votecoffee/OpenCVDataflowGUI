# Close small gaps after seeded MRI growth

Open [mri_morphology_cleanup.json](mri_morphology_cleanup.json) and run it once
in Debug or Balanced. The left filmstrip panel shows the confidence-connected
T1 region. The right shows that region after 3D closing. Both use the MRI
slice through the seed at crop XYZ `[24, 26, 20]`.

1. **Grow from the notebook seed** uses a one-voxel initial neighborhood,
   multiplier 2 and zero re-estimations. It writes foreground label 43.
2. **Close gaps with a 3D ball** selects only label 43, uses a one-voxel
   radius along every axis and writes label 43 back to the result.
3. **Count connected regions after closing** reports one face-connected
   component. The two overlap blocks compare their inputs with atlas label 43.

| Stage | Foreground voxels | Shared with atlas label 43 | Dice |
| --- | ---: | ---: | ---: |
| Before closing | 3,242 | 3,181 | 0.612 |
| After closing | 3,743 | 3,670 | 0.674 |

Closing added 501 voxels, 489 of them inside the atlas label. This is a result
for one taught crop. Change the radius or shape and compare what the two
panels and scores show. Use **Open** to try removing thin foreground
connections instead of closing gaps.
[Block settings](../../../docs/simpleitk.md#morphology-and-connected-components).

The workflow follows the cleanup section of
[SimpleITK Notebook 30](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/Python/30_Segmentation_Region_Growing.ipynb)
(Apache-2.0). The modified T1 and label excerpts are from the SPL-PNL Brain
Atlas, Brigham and Women's Hospital and the atlas contributors.
[Crop provenance, hashes and 3D Slicer license](../vector_region_growing_notebook/data/README.md).
