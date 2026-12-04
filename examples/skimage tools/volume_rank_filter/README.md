# Masked volume rank filtering

Install the SimpleITK and scikit-image extras, then open
[volume_rank_filter.json](volume_rank_filter.json) and run. The calibrated
uint16 input contains a box at intensity 310 with a single bright voxel at
850. Both rank branches use the box as their neighborhood and output masks.

**Remove the bright voxel** uses a radius-one ellipsoid to restore the center
to **310**. **Count contributing neighbors** reports **7** at the center
and **4** at a box corner. Outside the box, the output mask zeros both
responses. The last blocks show slices on the original physical grid.

The synthetic input and mask are provided by OpenCVDataflowGUI contributors
under the repository's MIT license. [build_example.py](build_example.py)
regenerates the project and fixtures in a fresh destination.
