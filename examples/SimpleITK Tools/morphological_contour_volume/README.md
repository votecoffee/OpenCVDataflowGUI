# Morphological active contours on a calibrated volume

Install `.[simpleitk,skimage]` in the app's environment and open
[morphological_contour_volume.json](morphological_contour_volume.json).
Both methods start from the same smaller ellipsoid. The graph measures Dice
against the [independent reference mask](assets/truth.mha) and previews the
center slice of the geodesic result.

| Method | Dice on the saved inputs |
| --- | --- |
| Morphological Chan–Vese | 0.9878 |
| Morphological geodesic active contour | 0.9610 |

The masks and edge indicator keep the original voxel spacing, origin, and
direction. The algorithms operate on voxel indices. The volumes are original
synthetic fixtures and use the repository's [MIT license](../../../LICENSE).

[Fixture generator with `--volume`](<../../skimage tools/morphological_contours/build_example.py>)
· [Block documentation](../../../docs/scikit-image.md#morphological-active-contours)
