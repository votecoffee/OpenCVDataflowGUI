# Correct MRI intensity bias

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. Intensities 20–1000 define the fitting mask. A shrink factor of
two per axis reduces the fit to **6,917 voxels**. The original and corrected
review blocks show native Z slice 14 through the same intensity window.

The estimated full-resolution bias field ranges from about **0.865 to
1.057**. In this run, the first fitting level meets the convergence
threshold after 11 iterations. The next two reach their limits of 10 and
5. Inspect **Bias** for the estimated field and the two measurement blocks
for the intensity statistics of the fixed expert regions.
[N4 block settings](../../../docs/simpleitk.md#correct-slowly-varying-intensity-bias).

The original MRI and expert labels are from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the MSD
contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
