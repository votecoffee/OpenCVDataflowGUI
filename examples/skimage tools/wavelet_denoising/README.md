# Wavelet denoising and cycle spinning

Install the optional `.[skimage]` tools, including PyWavelets, and open
[wavelet_denoising.json](wavelet_denoising.json). Run once. Compare the three
filtered images and their mean squared errors against the clean reference.
Each branch uses two Haar levels and soft coefficient shrinkage. The cycle-spin
branch applies BayesShrink over all 16 combinations of shifts from zero to
three pixels on each image axis, then averages the aligned solutions.

| Image | RMSE against clean (intensity units) |
| --- | ---: |
| Noisy observation | 14.86 |
| BayesShrink | 6.68 |
| VisuShrink | 8.06 |
| BayesShrink with cycle spinning | 5.32 |

Set both shifts to zero to reproduce the single-pass BayesShrink image.
Change the worker count to compare timing while retaining the same result.
The generated images are covered by the repository's [MIT license](../../../LICENSE).
[Fixture generator](build_example.py) · [Block contracts](../../../docs/scikit-image.md#wavelet-denoising-and-cycle-spinning)
