# Compare edge-guided Fast Marching fronts on MRI

Install the SimpleITK extra, open [mri_edge_speed_fronts.json](mri_edge_speed_fronts.json)
and click **Run**. Double-click the filmstrip to compare the fronts on the
MRI slice through the seed. The early front is on the left and the later
front is on the right. The brighter regions show which voxels each front
reached in that plane.

**Build a medical edge speed image** computes a Gaussian gradient in physical
units and maps strong gradients to lower speeds. Both branches start from
voxel `[18, 37, 11]` in the original MRI. The selected times are in the
units implied by the speed image. This example uses a relative speed scale.

| Stop time | Voxels reached in the volume | Reached pixels in the displayed slice |
| --- | ---: | ---: |
| 6 | 283 | 64 |
| 12 | 1,502 | 200 |

Select **Computed speed slice** to inspect the speeds and **Arrival time
slice** to inspect the travel times. The seed has time zero. An arrival
value of −1 identifies an unreached sample. You can adjust the speed
mapping or stop time and rerun to see how far the front advances.

## Use the tools in another graph

- **Build a medical edge speed image** (`sitk.edge_speed`) takes scalar
  2D or 3D intensities. **Gradient sigma** is in physical units. **Sigmoid**
  uses the midpoint to set the gradient where speed is 0.5. **Reciprocal**
  uses `1 / (1 + gradient / scale)`. Both keep the source's physical grid.
- **Medical fast marching** (`sitk.fast_marching`) accepts any finite,
  nonnegative scalar speed map. Give it one or more XY or XYZ seeds as
  zero-based index coordinates, physical coordinates, or a wired typed
  coordinate document. A zero speed or optional zero-valued mask forms a
  barrier. The block returns the UInt8 reached mask, Float64 arrival times,
  and the reached voxel count.

Adapted from the [official SimpleITK Fast Marching Segmentation example](https://simpleitk.readthedocs.io/en/latest/link_FastMarchingSegmentation_docs.html).
The input is an original scan from Medical Segmentation Decathlon Task04
Hippocampus under CC BY-SA 4.0. [Dataset attribution and source hashes](../assets/msd_hippocampus/README.md)
