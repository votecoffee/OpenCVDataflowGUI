# Locate points on a real MRI

Open [hippocampus_001.json](hippocampus_001.json) and run once. Open
**Coordinates** on each conversion block's Results tab. Both reverse
conversions use the MRI source as their reference grid.

| MRI index | Physical point | Returned nearest index | Inside |
| --- | --- | --- | --- |
| `[0, 0, 0]` | `[-1, -1, 1]` | `[0, 0, 0]` | Yes |
| `[17, 25, 17]` | `[-18, -26, 18]` | `[17, 25, 17]` | Yes |
| `[17.5, 25.25, 17]` | `[-18.5, -26.25, 18]` | `[18, 25, 17]` | Yes |
| `[35, 25, 17]` | `[-36, -26, 18]` | `[35, 25, 17]` | No |

The **Recover subvoxel locations** block returns the original indices.
**Inside count** is 3. The fourth point demonstrates an outside-grid
coordinate. The example keeps reporting enabled for all four points.
[Block settings and frame rules](../../../docs/simpleitk.md#convert-between-voxel-indices-and-physical-points).

The original MRI is from Medical Segmentation Decathlon Task04 Hippocampus,
Vanderbilt University Medical Center and the MSD contributors, under
CC BY-SA 4.0.
[Dataset credit and source hashes](../assets/msd_hippocampus/README.md).
