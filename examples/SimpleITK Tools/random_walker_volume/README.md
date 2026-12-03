# Random walker on a calibrated volume

Install `.[skimage,simpleitk]`, open
[random_walker_volume.json](random_walker_volume.json), and run once.
**Segment calibrated volume** takes sparse marker IDs 17 and 700 on the same
physical grid as the intensity volume. The example uses **Physical grid**
alignment because its markers are loaded from a separate aligned file.
**Review center label slice** shows the result in the preview.

**Measure ellipsoid overlap** compares class 700 against 825 known target
voxels. The saved result recovered 824, with **Dice 0.9994** on the tested
build. The output preserves the source spacing, origin, and orientation.

The synthetic volumes use the repository's [MIT license](../../../LICENSE).
[Fixture generator](build_example.py) · [Random walker contract](../../../docs/scikit-image.md#random-walker-segmentation)
