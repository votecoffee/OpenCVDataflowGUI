# Morphological reconstruction on a calibrated volume

Install `.[simpleitk,skimage]`, open
[reconstruction_volume.json](reconstruction_volume.json), and run it. Both
branches propagate a seed of 32,000 from the first region. Use the slice
previews to compare what happens in the region that touches it at one corner.

| Connectivity | Changed voxels | Corner-touching region |
| --- | --- | --- |
| 6 neighbors | 59 | Remains at background intensity 800. |
| 26 neighbors | 95 | Reconstructs to the constraint intensity of 29,000. |

A third, disconnected region remains at background intensity in both
branches. Both reconstructed volumes retain the original size, spacing,
origin, and direction. The volumes are synthetic and use the repository's
[MIT license](../../../LICENSE).

[Fixture generator with `--volume`](<../../skimage tools/morphological_reconstruction/build_example.py>)
· [Block documentation](../../../docs/scikit-image.md#morphological-reconstruction)
