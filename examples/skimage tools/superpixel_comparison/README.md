# Superpixel comparison

Install `.[skimage]`, open [superpixel_comparison.json](superpixel_comparison.json),
and run it. Compare the label and boundary outputs of all three branches.
With the saved settings and polygon, these are the region counts visible in
the selection.

| Method | Regions | How it uses the polygon |
| --- | --- | --- |
| SLICO | 60 | Places seeds and fits regions inside the polygon. |
| Felzenszwalb | 14 | Fits the whole frame and clips labels and boundaries. |
| Quickshift | 41 | Fits the whole frame and clips labels and boundaries. |

Quickshift also exposes full-frame **parents** and **link_distances** data
before the distance cut. To compare segmentation at a different cut, change
**Maximum distance** and run again. Move a point in **Editable shared
region** to see how the selection affects each branch.

The 16-bit panel has a known material seam and two darker circles. It is
original synthetic data under the repository's [MIT license](../../../LICENSE).

[Fixture generator](build_example.py) · [Block documentation](../../../docs/scikit-image.md#felzenszwalb-and-quickshift)
