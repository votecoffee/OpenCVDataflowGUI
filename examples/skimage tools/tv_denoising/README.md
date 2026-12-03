# Total variation denoising comparison

Install the optional `.[skimage]` tools and open [tv_denoising.json](tv_denoising.json).
Run once to compare Chambolle, split Bregman, and OpenCV TV-L1 on the same
noisy grayscale target. Each **error** block reports mean squared error against
the clean reference. The denoiser thumbnails show the filtered images.

The clean reference has an intensity step of 124 at the center seam. Across
rows 10–79, the mean difference between the two columns touching the seam
shows how much of the local edge survives smoothing.

| Image | RMSE against clean (intensity units) | Mean step at seam |
| --- | ---: | ---: |
| Noisy observation | 13.04 | 119.13 |
| Chambolle | 2.89 | 110.64 |
| Bregman (isotropic) | 4.39 | 91.27 |
| OpenCV TV-L1 | 4.06 | 111.14 |

These results describe this fixture and the saved weights. Increasing the
Chambolle weight or decreasing the Bregman weight gives stronger smoothing.
Try the Bregman **Variation** dropdown to compare isotropic and anisotropic
filtering on the disk and the narrow vertical bar.

The clean and seeded-noise images are original fixtures covered by the
repository's [MIT license](../../../LICENSE).
[Fixture generator](build_example.py) · [Block contracts](../../../docs/scikit-image.md#total-variation-denoising)
