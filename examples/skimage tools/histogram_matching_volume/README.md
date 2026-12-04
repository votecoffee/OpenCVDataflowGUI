# Volume histogram matching

Install the SimpleITK and scikit-image extras, then open
[histogram_matching_volume.json](histogram_matching_volume.json) and run.
The synthetic source and reference volumes have different shapes and physical
grids. Raw histogram matching transfers the reference intensity distribution
to the source while retaining its signed 16-bit output and its physical grid.
**Review the matched slice** shows the result on the rotated source grid.

The synthetic volumes are provided by OpenCVDataflowGUI contributors under
the repository's MIT license. [build_example.py](build_example.py)
regenerates the project and fixtures in a fresh destination.
