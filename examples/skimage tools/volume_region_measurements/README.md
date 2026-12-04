# Volume region measurements

Install the SimpleITK and scikit-image extras, open
[volume_region_measurements.json](volume_region_measurements.json), and run.
Select **Measure both regions** and open its **Measurements** output to see
the report. The source goes to both the labeler and the intensity input so
each label's measurements include its original signal values.

Each voxel occupies **1.5 mm³**. The cuboids have known sizes and intensities.
The physical centroids include the source origin and a 90° grid rotation.

| ID | Voxels | Volume (mm³) | Centroid XYZ (mm) | Mean intensity |
| --- | ---: | ---: | --- | ---: |
| 1 | 60 | 90 | (3.25, -3, 36) | 120 |
| 2 | 36 | 54 | (-3.5, 0, 45) | 210 |

The report also shows inclusive/exclusive voxel bounds, physical lengths
along the grid axes, and each region's inertia tensor in physical XYZ.
The two slice blocks let you inspect the original label IDs after
measurement.

The repository contributors provide the synthetic volume under the MIT
license. [build_example.py](build_example.py) regenerates the graph and
volume in a fresh destination.
