# Compare MRI derivative responses

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. The filmstrip shows gradient magnitude, direct Laplacian, and LoG
from left to right on native Z slice 14.

![MRI processing comparison](comparison.png)

| View | Response | Display window |
| --- | --- | --- |
| Gradient | Magnitude of the direct physical gradient | 0 to 65 |
| Laplacian | Signed direct Laplacian | −50 to 50 |
| Laplacian of Gaussian | Signed LoG with physical sigma 1 and scale normalization | −50 to 50 |

Zero is midgray in the two signed views. Open **Gradient** on the
gradient block to inspect the vector output. Changing **Spacing mode**
to **Voxel** evaluates derivatives in unit-voxel coordinates.
[Derivative settings](../../../docs/simpleitk.md#measure-medical-image-derivatives).

The MRI is from Medical Segmentation Decathlon Task04 Hippocampus,
Vanderbilt University Medical Center and the MSD contributors, under
CC BY-SA 4.0. The comparison image uses the same license.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
