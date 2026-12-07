# Recover a known MRI translation

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug
or Balanced. One branch resamples the MRI with a known output-to-input
offset of `[2, -2, 1]`. A second branch applies that same offset to
the supplied expert labels.

**Estimate the fixed-to-moving translation** uses the original and shifted
intensities to recover an offset near `[-2, 2, -1]`. Its homogeneous
matrix goes to a separate nearest-neighbor resampler for the shifted
labels. Label 1 Dice against the expert map rises from **0.503** before
alignment to **1.000** after alignment. The two review views show the
moving and aligned images with their corresponding labels on the same
physical slice.
[Registration direction and settings](../../../docs/simpleitk.md#register-medical-images-with-a-translation).

The original MRI and expert annotation are from Medical Segmentation
Decathlon Task04 Hippocampus, Vanderbilt University Medical Center and
the MSD contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
