# Convex hull on a calibrated volume

Install `.[simpleitk,skimage]`, open [convex_hull_volume.json](convex_hull_volume.json),
and run it. Two rectangular blocks start with 560 foreground voxels.
The hull contains **952 voxels**. The **Added** output marks the **392 voxels**
in the span between the blocks.

Both outputs preserve the input grid, including its anisotropic spacing,
origin, and direction. Review the center slices in the two converter blocks.
The volume is original synthetic data under the repository's
[MIT license](../../../LICENSE).

[Fixture generator with `--volume`](<../../skimage tools/convex_hull_masks/build_example.py>)
· [Block documentation](../../../docs/scikit-image.md#convex-hull-masks)
