# Evolve an MRI contour toward edges

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. Fast marching produces a 123-voxel starting region from native
seed `[18, 37, 11]` on a uniform speed image. The geodesic block converts
the region to a signed distance field and moves the contour using the MRI
gradient. Open **Overlay evolved contour on the MRI** to see the updated
region in amber on the plane through the seed.

| Stage | Segmented voxels | Dice against expert label 1 |
| --- | ---: | ---: |
| Starting region | 123 | 0.170 |
| Evolved contour | 464 | 0.465 |

The saved run stops at 40 iterations with a final RMS change of about
0.089. Try changing **Propagation**, **Curvature**, or **Max iterations**
and compare **Measure evolved overlap**. The expert labels feed the
overlap checks. This example demonstrates how to initialize, evolve and
evaluate a contour on one scan.
[Geodesic contour ports and settings](../../../docs/simpleitk.md#evolve-a-geodesic-active-contour).

The MRI and expert labels are from Medical Segmentation Decathlon Task04
Hippocampus, Vanderbilt University Medical Center and the MSD contributors,
under CC BY-SA 4.0. [Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
