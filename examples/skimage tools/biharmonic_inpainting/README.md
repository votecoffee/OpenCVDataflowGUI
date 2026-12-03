# Biharmonic inpainting

Install the optional `.[skimage]` tools and open
[biharmonic_inpainting.json](biharmonic_inpainting.json). Run once. The mask
marks a dark disk and a saturated stripe on a known 16-bit surface.
Both solvers repair the same 405 pixels and preserve the known samples.

**Combined sparse solve** and **Separate region solves** produce identical
16-bit images for this fixture. **Error over filled pixels** reports mean
squared error against the clean reference. The RMSE over those pixels drops
from 31,634.22 to 17.12 in the original intensity units.

The example uses **Pixel grid** mask alignment because its mask was saved
as a separate image on the same grid. The generated images use the
repository's [MIT license](../../../LICENSE).
[Fixture generator](build_example.py) · [Block contract](../../../docs/scikit-image.md#biharmonic-inpainting)
