# Reverse a known MRI displacement

Open [MRI inverse round trip](mri_inverse_roundtrip.json) and run once in
Balanced or Debug. This offline project reuses the known synthetic vector field
from the [B-spline example](../bspline_notebook/README.md). The forward field is
applied to MRI intensities with linear interpolation and to expert labels with
nearest neighbor.

1. Open **Compute and verify the reverse field**. Its **Info** reports that
   all **62,475 voxels** satisfy the **0.005 mm** round-trip residual limit.
   The maximum measured residual is 0.00499995 mm and the valid mask covers
   the full volume.
2. Compare the two label-overlap blocks. Expert-label 1 Dice rises from
   **0.760 to 0.989** after the verified reverse field is applied.
3. Double-click the filmstrip result to compare slice 15 before, during and
   after the round trip. Open **Round-trip residual · slice 15** to see the
   residuals from black at 0 mm to white at 0.005 mm.

![Original, warped, and restored MRI slices, left to right](roundtrip-preview.png)

[Settings, coverage and failure behavior](../../../docs/simpleitk.md#invert-a-medical-displacement-field).

The MRI, labels and preview are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The source is Medical Segmentation Decathlon Task04 Hippocampus case 001,
Vanderbilt University Medical Center and the MSD contributors. The preview
shows three windowed slices, including original, warped and restored versions,
enlarged threefold with nearest-neighbor display scaling.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
