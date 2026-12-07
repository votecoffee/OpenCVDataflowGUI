# Resample labels onto a real MRI grid

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or Balanced.
Compare the expert-label, shifted and restored thumbnails.

1. **Read MRI reference grid** supplies the size, spacing, origin and direction.
   **Read expert hippocampus labels** supplies the samples.
2. **Translate labels by two X voxels** uses nearest-neighbor sampling, keeps
   the unsigned 8-bit labels and fills with background label zero. The affine
   adds +2 in physical X when mapping output points back to the moving image.
   On this scan the X index direction is negative, so the label appears two
   voxels farther along the positive X index.
3. **Resample with the inverse shift** reverses the change. The expert labels
   are clear of the shifted boundary, so the full label volume is recovered.
   **Verify restored expert labels** reports Dice and Jaccard of 1.0 for label 1.

This example uses a known transform to demonstrate resampling on an MRI grid.
It checks geometry and label preservation. For parameters and transform
direction see the [resampling guide](../../../docs/simpleitk.md#resample-an-image-onto-a-reference-grid).

The MRI and expert segmentation come from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the MSD
contributors, under CC BY-SA 4.0.
[Dataset attribution and exact source hashes](../assets/msd_hippocampus/README.md).
