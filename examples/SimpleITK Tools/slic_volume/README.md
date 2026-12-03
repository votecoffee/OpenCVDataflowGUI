# Masked SLIC supervoxels

Install `.[simpleitk,skimage]` and open [slic_volume.json](slic_volume.json).
Run the project to fit supervoxels inside an ellipsoid mask on the calibrated
grid. View the label and boundary slices along the Y axis. The source spacing
is 0.65, 0.9, and 1.8 in XYZ order. Both output volumes preserve this spacing
and the source origin and direction.

The saved mask contains **4,369 voxels**. A target of 32 yields **25
supervoxels** on the fixture. Each stays on its side of the synthetic
intensity seam. The supplied volumes are original and use the repository's
[MIT license](../../../LICENSE).

[Fixture generator with `--volume`](<../../skimage tools/slic_superpixels/build_example.py>)
· [Block documentation](../../../docs/scikit-image.md#slic-superpixels-and-supervoxels)
