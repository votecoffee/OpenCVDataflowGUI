# Refine a known MRI affine transform

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug
or Balanced. The project resamples a real MRI with known nonuniform
scaling, shear, rotation and translation. The same output-to-input
matrix resamples the expert labels with nearest-neighbor interpolation.

The similarity block gives an initial alignment. The affine block
uses its matrix and fits the remaining distortion to the MRI intensities.
At four physical sample points, the largest error relative to the known
inverse transform falls from **2.22 mm** after the similarity fit to
**0.20 mm** after the affine fit. The fitted matrix drives a separate
resampler for the moved labels. Label 1 Dice rises from **0.688** before
alignment to **0.968** after affine refinement. The two review blocks
show the moving and aligned images with their corresponding label
overlays on the same physical plane.
[Affine registration settings](../../../docs/simpleitk.md#register-medical-images-with-an-affine-transform).

The MRI and expert annotation are from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the
MSD contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
