# Calibrated volume Gaussian

Install the SimpleITK and scikit-image extras, then open
[calibrated_volume_gaussian.json](calibrated_volume_gaussian.json) and run.
The input is a single impulse on a rotated grid with XYZ spacings of
0.5, 1, and 2 physical units.

**Blur by 2 physical units** uses voxel sigmas of **4, 2, 1**, so the
physical blur width is the same on all three axes. **Blur by 2 voxels**
uses the same number of voxels per axis, so the physical sigmas are
**1, 2, 4**. Each branch reviews a center slice, and the Info output reports
both sigma conventions.

The synthetic volume is provided by OpenCVDataflowGUI contributors under the
repository's MIT license. [build_example.py](build_example.py) regenerates
the project and volume in a fresh destination.
