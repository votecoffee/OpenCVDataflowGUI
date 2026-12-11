# Refine a landmark fit with MRI intensities

Open [mri_intensity_refinement.json](mri_intensity_refinement.json) and run
in Debug or Balanced. The left filmstrip panel shows the landmark alignment
and the right shows the intensity-refined slice. Both share the fixed MRI
grid and the same display window.

1. The graph applies a known affine perturbation to the MRI and its labels.
   It uses linear interpolation for intensities and nearest neighbor for labels.
2. **Fit a starting affine from noisy landmark pairs** uses eight synthetic
   correspondences. A zero weight excludes the ninth pair.
3. **Refine at three resolutions** starts from that fit and minimizes the native
   correlation metric. Its shrink factors are `[4, 2, 1]` and smoothing sigmas
   are `[2, 1, 0]` mm. Intensity masks constrain metric evaluation.
4. Two nearest-neighbor resamplers replay the grid-bound transform records
   on the moved labels. The expert label feeds only the overlap checks.

| Stage | Dice for label 1 | Largest error at four sampled physical points |
| --- | ---: | ---: |
| After the imposed motion | 0.688 | — |
| After landmark initialization | 0.921 | 0.743 mm |
| After intensity refinement | 0.969 | 0.202 mm |

These values describe one controlled replay. The point errors are measured
against the inverse of the known affine perturbation. Inspect **Info** to see
the initial and final metric values, accepted samples, and the stop condition
at each level. Select **Execution mode → Isolated** to run fitting and
resampling in a separate worker with its own time and thread limits.
[Registration settings](../../../docs/simpleitk.md#register-medical-images-from-coarse-to-fine).

The project follows the multiresolution workflow in
[SimpleITK Notebook 60](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/Python/60_Registration_Introduction.ipynb)
(Apache-2.0). It uses original Medical Segmentation Decathlon Task04
Hippocampus MRI and expert labels, case 001, from Vanderbilt University
Medical Center and the MSD contributors (CC BY-SA 4.0). The affine
perturbation and landmark offsets are generated controls.
[Dataset provenance](../assets/msd_hippocampus/README.md).
