# Start MRI registration from landmarks

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug
or Balanced. The MRI and expert labels are real. The project applies a
known affine distortion and uses synthetic landmark pairs with added
position error. Each **Voxel index to physical point** block converts
its landmarks using the corresponding MRI grid.

The initializer uses eight pairs to fit a starting matrix. A weight of
zero excludes the ninth pair, and its **5.97 mm** residual is visible
in **Residuals**. The included pairs have a weighted RMS error of
**0.74 mm**. The affine registration block refines the starting
matrix using the intensities and sends it to a separate nearest-neighbor
label resampler. The largest error across four sampled physical points
falls from **0.74 mm** to **0.20 mm** after refinement. Expert-label 1
Dice improves from **0.688** before alignment to **0.967** after refinement.
[Landmark initializer settings](../../../docs/simpleitk.md#initialize-registration-from-paired-landmarks).

The original MRI and expert annotation are from Medical Segmentation
Decathlon Task04 Hippocampus, Vanderbilt University Medical Center and
the MSD contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
