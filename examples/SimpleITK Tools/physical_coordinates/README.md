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
coordinate. With **Fail if outside** off, the conversion reports all four
points without marking the ticket failed. Toggle it on in the forward
conversion to see the failure reason while retaining the coordinate data.

Double-click the filmstrip result for `hippocampus_001` to see the two
cyan markers on axial slice **Z = 17**. The origin point is on a different
slice and the fourth point lies beyond the image footprint.

![Axial MRI with two cyan landmarks at the center](axial-landmarks.png)

[Block settings and frame rules](../../../docs/simpleitk.md#convert-between-voxel-indices-and-physical-points).

The original MRI is from Medical Segmentation Decathlon Task04 Hippocampus,
Vanderbilt University Medical Center and the MSD contributors, under
CC BY-SA 4.0.
[Dataset credit and source hashes](../assets/msd_hippocampus/README.md).
