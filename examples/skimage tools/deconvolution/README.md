# Deconvolution with a known point-spread function

Install the optional `.[skimage]` tools and open [deconvolution.json](deconvolution.json).
Run once and compare the three restored images and the mean squared errors
against the clean reference. Each solver uses the same centered 9 × 9 Gaussian
point-spread function (PSF) with sigma 1.8 pixels. The observation includes a
small amount of seeded noise.

| Image | RMSE against clean target | RMSE after reapplying PSF against ideal blurred target |
| --- | ---: | ---: |
| Blurred observation | 18.27 | 5.52 |
| Richardson–Lucy | 14.63 | 1.05 |
| Wiener–Hunt | 13.51 | 0.60 |
| Unsupervised Wiener–Hunt | 12.84 | 0.62 |

All error values are in 8-bit intensity units. Reapplying the PSF measures
how well each estimate explains the blur. Inspect edges around the bar and disk
for ringing while changing the iteration count or Wiener balance.
**Unsupervised Wiener–Hunt** reports its sampled noise and prior precision
in the `chains` output.

The generated images use the repository's [MIT license](../../../LICENSE).
[Fixture generator](build_example.py) · [Deconvolution contracts](../../../docs/scikit-image.md#deconvolution)
