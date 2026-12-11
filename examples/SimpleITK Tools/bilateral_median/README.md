# Compare bilateral and median MRI smoothing

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. The filmstrip shows original, bilateral and median views from left to
right on native Z slice 14 with a shared display window.

![MRI processing comparison](comparison.png)

| Filter | Saved settings | Effective voxel radius XYZ | Output |
| --- | --- | --- | --- |
| Bilateral | Spatial sigma 1.2, intensity sigma 12 | `[3, 3, 3]` | Float32 |
| Median | Physical radius 1.25 | `[1, 1, 1]` | Original UInt8 |

Inspect **Info** to see how the physical settings translate to voxel
neighborhoods. Change the bilateral **Range sigma** to compare how much
intensity differences affect averaging.
[Filter settings and mask behavior](../../../docs/simpleitk.md#apply-bilateral-or-median-smoothing).

The original MRI is from Medical Segmentation Decathlon Task04 Hippocampus,
Vanderbilt University Medical Center and the MSD contributors, under
CC BY-SA 4.0. The comparison image uses the same license.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
