# Grow a region from paired T1 and T2 MRI

Open [mri_vector_region_growing.json](mri_vector_region_growing.json) and run
once in Debug or Balanced. The filmstrip shows the initial fit on the left
and the fit after two re-estimations on the right, both over the same T1 slice.
You can also inspect the T2 slice from the connected volume.

1. **Combine aligned T1 and T2** creates a two-component medical image.
   **Physical grid** mode accepts the two distinct file tickets. The image
   grids must match exactly.
2. Both growth blocks use the notebook's physical seed
   `[-5.625, -8.625, 13.125]`, at crop voxel XYZ `[24, 26, 20]`. The
   initial radius is one voxel and the Mahalanobis distance multiplier is four.
3. Inspect `info` for the fitted means and two-channel covariance.
   The atlas labels feed only the overlap measurements.

| Growth | Grown voxels | Shared with atlas label 43 | Dice |
| --- | ---: | ---: | ---: |
| Initial fit | 2,575 | 2,545 | 0.524 |
| Two re-estimations | 3,973 | 3,880 | 0.698 |

The reference label has 7,145 voxels in this crop. The measurements describe
one taught crop. Change **Multiplier** or **Iterations** to explore how the
mask grows. [Block settings](../../../docs/simpleitk.md#grow-regions-using-multiple-medical-channels).

This is the vector workflow from [SimpleITK Notebooks 30](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/Python/30_Segmentation_Region_Growing.ipynb).
The modified crops are from the SPL-PNL Brain Atlas.
[Dataset provenance and license](data/README.md).
