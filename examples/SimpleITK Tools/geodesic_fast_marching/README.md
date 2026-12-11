# Refine a seeded contour on MRI

Open [mri_geodesic_contour.json](mri_geodesic_contour.json) and run once in Debug
or Balanced. Double-click the filmstrip result to zoom in. The left panel highlights
the starting region and the right panel highlights the evolved contour on the same
axial MRI slice.

1. **Build one shared edge potential** maps large MRI gradients to small values.
2. **Seed the starting mask** propagates a front from native XYZ index `[18, 37, 11]`
   until arrival time 6.
3. **Evolve the contour toward edges** builds a signed distance field from the mask
   and uses that same potential to evolve it in 3D.
4. Open either **vs expert label 1** block and inspect its `metrics` output. The
   expert label image feeds only the measurement blocks.

| Case 001 | Predicted voxels | Overlap with expert label 1 | Dice |
| --- | ---: | ---: | ---: |
| Starting mask | 283 | 278 | 0.346 |
| Evolved contour | 1,137 | 825 | 0.670 |

The expert label contains 1,324 voxels. The evolved contour reaches the
40-iteration cap before the RMS tolerance of 0.01. Try adjusting **Propagation**,
**Curvature**, or **Max iterations**, then compare both Dice and the overlay.
These settings were selected on this one scan.
[Geodesic contour ports and settings](../../../docs/simpleitk.md#evolve-a-geodesic-active-contour).

This project accompanies [SimpleITK Notebooks 31, Levelset Segmentation](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/Python/31_Levelset_Segmentation.ipynb)
(Apache-2.0). It uses the geodesic method and its edge potential as described in the
[ITK Software Guide, Level Set Segmentation](https://itk.org/ItkSoftwareGuide.pdf#page=846).
The MRI and expert labels are from Medical Segmentation Decathlon Task04
Hippocampus, Vanderbilt University Medical Center and the MSD contributors
(CC BY-SA 4.0). [Data attribution and source hashes](../assets/msd_hippocampus/README.md).
