# Masked SLIC on a 16-bit color panel

Install `.[skimage]`, open [slic_superpixels.json](slic_superpixels.json), and
run it. **Editable panel region** limits where SLICO seeds and assigns labels.
Change the polygon with the Shape Region editor and run again. Use **Measure
superpixels** to inspect the area, bounds, and center of each returned label.

The saved selection contains **6,726 pixels**. A target of 54 yields **49
superpixels**, all within the polygon. No superpixel crosses the known color
seam on this fixture. The 16-bit panel is original synthetic data under the
repository's [MIT license](../../../LICENSE).

[Fixture generator](build_example.py) · [Block documentation](../../../docs/scikit-image.md#slic-superpixels-and-supervoxels)
