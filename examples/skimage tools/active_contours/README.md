# Active contours on a blurred target

Install `.[skimage]`, open [active_contours.json](active_contours.json), and
run it. **Edit starting circle** feeds the same initial outline to both blocks.
Adjust it in the Shape Region editor and run again to see how initialization
affects both results.

| Block | Result on the saved inputs |
| --- | --- |
| Edit starting circle | 0.8231 mask intersection over union against the reference |
| Follow edges | 0.9720. The result image shows the initial and refined paths. The block also emits subpixel points. |
| Fit inside and outside | 0.9941 after 250 iterations. Inspect the binary mask, signed level set, or per-iteration energy values. |

The 16-bit image simulates a blurred ellipse with seeded noise. The
[reference mask](assets/truth.png) comes from the ellipse geometry before
blur and noise. The fixtures are original and use the repository's
[MIT license](../../../LICENSE).
[Fixture generator](build_example.py) · [Block documentation](../../../docs/scikit-image.md#active-contours-and-chanvese)
