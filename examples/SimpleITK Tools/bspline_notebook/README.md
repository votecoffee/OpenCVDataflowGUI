# Recover a local MRI deformation and check its Jacobian

Open [MRI B-spline quality](mri_bspline_quality.json) and run once in
Balanced or Debug. The graph uses the bundled MRI and expert labels for
Medical Segmentation Decathlon Task04 case 001. It runs offline.

1. A smooth synthetic displacement warps the MRI and the expert label map.
   The intensity branch uses linear interpolation. The label branch uses
   nearest neighbor to preserve the label IDs.
2. **Fit local deformation from MRI intensities** uses a three-interval
   cubic mesh and two image resolutions. It runs in an isolated worker.
   The output vector maps a fixed-grid physical point to the moving image.
3. **Replay the fitted field on integer labels** applies that vector field
   to the warped labels. The two overlap blocks compare label 1 against the
   original expert annotation. Dice rises from **0.760 to 0.950**. The
   fitted and known fields composed at four sampled physical points return
   within **0.60 mm** of their starting positions.
4. **Measure local volume change** evaluates the fitted field on all 62,475
   voxels. The measured determinant spans **0.765–1.326**. The gate accepts
   positive determinants from 0.70 to 1.35 and allows zero folds. Both
   diagnostic masks are empty on this case.
5. Double-click the filmstrip result. From left to right it shows the moving
   MRI, the aligned MRI and the determinant at slice 15. In the right panel,
   darker values indicate compression and brighter values indicate
   expansion. The display window is 0.65–1.35, centered at 1.

The registration workflow follows [SimpleITK 2.5.7 ImageRegistrationMethodBSpline1](https://simpleitk.readthedocs.io/en/v2.5.7/link_ImageRegistrationMethodBSpline1_docs.html).
This graph uses its own test image, perturbation and optimizer settings.
[Block settings and outputs](../../../docs/simpleitk.md#register-local-medical-deformation-with-b-splines).

The [MRI and labels](../assets/msd_hippocampus/README.md) are from Vanderbilt
University Medical Center and the MSD contributors, licensed CC BY-SA 4.0.
The [synthetic vector field](known_displacement.mha) contains three analytic
sinusoidal displacements in millimeters on the MRI grid.
Its SHA-256 is `ea07918841f2a794bec866bee95d94b9260abaeef5cd97b931b99f8dfc2b1f91`.
