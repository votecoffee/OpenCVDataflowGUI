# Invert a known MRI displacement

Open [hippocampus_001.json](hippocampus_001.json) and run once. The
project reuses the original synthetic field from the [B-spline MRI
example](../bspline_registration/README.md) to warp the MRI and expert
labels. **Invert medical displacement field** then estimates the reverse
mapping and verifies the physical round trip at every target voxel.

All **62,475 voxels** satisfy the **0.005 mm** residual tolerance.
Separate resamplers use the accepted inverse to restore the MRI and
labels. Expert-label 1 Dice rises from **0.760** before recovery to
**0.989** afterward. The inverse block's **Valid mask** and **Residual**
show the per-voxel checks, and the review blocks show the before and
after images on the same slice.
[Inverse field settings](../../../docs/simpleitk.md#invert-a-medical-displacement-field).

The original MRI and expert annotation are from Medical Segmentation
Decathlon Task04 Hippocampus, Vanderbilt University Medical Center and
the MSD contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
