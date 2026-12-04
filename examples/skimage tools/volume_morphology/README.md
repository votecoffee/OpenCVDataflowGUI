# Volume morphology

Install the SimpleITK and scikit-image extras, then open
[volume_morphology.json](volume_morphology.json) and run. All four branches
use a radius-one ellipsoid on the same calibrated volume. The input contains
a bright box, one dim voxel inside it, and an isolated bright voxel outside.

- **Erode the binary foreground** shrinks the 7 × 7 × 7 box to **125** voxels and removes the isolated voxel.
- **Dilate the binary foreground** grows the box and isolated voxel to **644** foreground voxels in total.
- **Open the grayscale volume** removes the isolated bright voxel.
- **Close the grayscale volume** fills the dim center voxel to the surrounding intensity of **310**.

Each branch previews the center slice. The Info output reports the
footprint, boundary mode, and changed voxel count.

The synthetic volume is provided by OpenCVDataflowGUI contributors under
the repository's MIT license. [build_example.py](build_example.py)
regenerates the project and fixture in a fresh destination.
