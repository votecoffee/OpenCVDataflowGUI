# Inspect MRI deformation quality

Open [hippocampus_001.json](hippocampus_001.json) and run once. The graph
inspects the known synthetic displacement from the [B-spline MRI example](../bspline_registration/README.md).
It displays out-of-range voxels on a determinant slice and on the same
physical slice of the original MRI.

The field has **zero folded voxels** and determinants between **0.731**
and **1.281**. With the limits set to **0.82–1.18**, the block flags
**8,862 of 62,475 voxels (14.2%)**. The example allows that fraction so
you can review the flagged regions. Lower **Maximum out of range
fraction** to use the same limits as a pass/fail check.
[Jacobian quality settings](../../../docs/simpleitk.md#measure-displacement-jacobian-and-quality).

The original MRI is from Medical Segmentation Decathlon Task04
Hippocampus, Vanderbilt University Medical Center and the MSD
contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
