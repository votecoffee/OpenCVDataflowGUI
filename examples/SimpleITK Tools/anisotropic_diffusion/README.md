# Compare MRI smoothing methods

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. The three review blocks show native Z slice 14 of the original,
Gaussian-smoothed and diffusion-smoothed MRI. They all use the same
intensity window from 10 to 110.

Gaussian uses a standard deviation of one physical unit. Gradient
diffusion uses 12 iterations, conductance 2.0, and an automatic step of
0.0625 on the MRI grid. Open **Info** on the diffusion block to see the
working spacing and step. Change **Method** to **Curvature** and run again
to compare the second diffusion method on the same slice.
[Diffusion block settings](../../../docs/simpleitk.md#smooth-medical-images-with-anisotropic-diffusion).

The MRI is from Medical Segmentation Decathlon Task04 Hippocampus,
Vanderbilt University Medical Center and the MSD contributors, under
CC BY-SA 4.0. [Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
