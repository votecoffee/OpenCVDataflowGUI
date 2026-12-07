# Recover a known rigid MRI transform

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug
or Balanced. The project resamples the MRI with rotations of 2°, −3°
and 6° about X, Y and Z around its physical center, then adds a physical
translation of `[2, -2, 1]`. The matrix for this synthetic change maps
output points to input points. The same matrix moves the expert labels
using nearest-neighbor interpolation.

The registration block fits the fixed-to-moving transform using the
original and moved MRI intensities. That transform approximates the
inverse of the matrix used to create the moved data. A separate resampler
applies it to the moved labels. Label 1 Dice against the original expert
map rises from **0.461** to **0.972**. Compare the moving and aligned
review views on the same physical slice.
[Registration direction and settings](../../../docs/simpleitk.md#register-medical-images-with-a-rigid-transform).

The MRI and expert annotation are from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the
MSD contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
