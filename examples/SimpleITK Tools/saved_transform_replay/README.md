# Replay a saved MRI transform

Open [hippocampus_001.json](hippocampus_001.json) and run once. The graph
loads [hippocampus_001.transform.json](hippocampus_001.transform.json), a
fit from the [coarse-to-fine MRI example](../multiresolution_registration/README.md).
The loader checks the file SHA-256 and the content revision. Each resampler
checks both physical grids before applying the recorded matrix.

The intensity resampler uses the settings from the fit record. The label
resampler uses nearest-neighbor interpolation. Both reproduce the fitted
example voxel for voxel in the verified environment, and expert-label
Dice is **0.979**. The graph runs without an optimizer block.
[Save and replay settings](../../../docs/simpleitk.md#save-and-replay-a-medical-transform).

The MRI and expert annotation are from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the
MSD contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
