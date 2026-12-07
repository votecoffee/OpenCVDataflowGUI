# Clean up an MRI label volume

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. Compare the original MRI and **Close MRI grayscale dips**.
The grayscale branch uses a one-voxel cross and preserves the source depth.

On the label branch, **Open label 1 with a physical ball** uses a radius
of 1.5 source physical units. **Label and sort the remaining volume**
discards components smaller than eight voxels. **Measure the retained
component** reports one component of **1,246 voxels**. The original expert
label 1 contains 1,324 voxels.

Open **Review the largest retained component** to see the result in amber
over the grayscale MRI plane. In Debug, the block's linked viewer lets you
browse the volume. [Kernel and component settings](../../../docs/simpleitk.md#morphology-and-connected-components).

The original MRI and expert labels come from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the MSD
contributors, under CC BY-SA 4.0.
[Dataset attribution and exact source hashes](../assets/msd_hippocampus/README.md).
