# Volume Laplacian on a quadratic field

Install the SimpleITK and scikit-image extras, then open
[volume_laplacian.json](volume_laplacian.json) and run. The signed
synthetic field is `2X² + 3Y² − Z²` in centered physical coordinates. Its
source spacings are 0.5, 1, and 2 units along X, Y, and Z.

Both branches use the native negative Laplacian sign. The sample-index
branch measures **+1** in the interior. The physical branch compensates
for the unequal spacings and measures **−8**. The last blocks report the
mean after cropping the border from each center slice.

The synthetic volume is provided by OpenCVDataflowGUI contributors under the
repository's MIT license. [build_example.py](build_example.py) regenerates
the project and fixture in a fresh destination.
