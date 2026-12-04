# Volume footprints

Install the SimpleITK and scikit-image extras, open
[volume_footprints.json](volume_footprints.json), and run.
A single bright voxel makes the full footprint visible in the output volume.
Each branch shows a center slice and reports the active voxel count in Info.

| Branch | Expected active voxels |
| --- | ---: |
| Radius-three strict ball dilation | 123 |
| Radius-three approximate ball sequence dilation | 171 |
| Radius-two octahedron rank maximum | 25 |
| 7 × 3 × 5 separable cuboid dilation | 105 |

The shapes use voxel coordinates. All branches preserve the calibrated grid
and source ticket. To compare with the approximate sequence, turn off
**Strict radius** on the first branch and run again. The enlarged single
ball has **179 active voxels**.

The repository contributors provide the synthetic volume under the MIT
license. [build_example.py](build_example.py) regenerates the graph and
volume in a fresh destination.
