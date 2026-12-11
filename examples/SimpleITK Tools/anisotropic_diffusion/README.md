# Compare MRI smoothing methods

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. The filmstrip compares the original and Gaussian views on top, with
gradient and curvature diffusion below. All four show native Z slice 14
with the same 10–110 display window.

![MRI processing comparison](comparison.png)

Gaussian uses a standard deviation of one physical unit. Gradient
diffusion uses 12 iterations, conductance 2.0, and an automatic step of
0.0625 on the MRI grid. Open **Info** on the diffusion block to see the
working spacing and step. Both diffusion blocks update conductance every
two iterations.
[Diffusion block settings](../../../docs/simpleitk.md#smooth-medical-images-with-anisotropic-diffusion).

The MRI is from Medical Segmentation Decathlon Task04 Hippocampus,
Vanderbilt University Medical Center and the MSD contributors, under
CC BY-SA 4.0. The comparison image uses the same license.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
