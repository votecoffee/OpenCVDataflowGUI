# Recover a known MRI similarity transform

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug
or Balanced. The project resamples a real MRI with an output-to-input
transform that scales by 1.06 about the physical grid center, rotates
about Y, then X, then Z, and translates by `[1.5, -1.5, 0.75]` in
millimeters. The same transform resamples the expert labels with nearest
interpolation.

The similarity block recovers the fixed-to-moving transform from the
intensities. It fits a scale of approximately **0.932**, compared with
the expected inverse scale of **0.943**. A separate nearest-neighbor
resampler applies the fit to the moved labels. Label 1 Dice rises from
**0.546** to **0.960**. The two review blocks show the moving and aligned
images with their corresponding label overlays on the same physical plane.
[Similarity registration settings](../../../docs/simpleitk.md#register-medical-images-with-a-similarity-transform).

The MRI and expert annotation are from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the
MSD contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
