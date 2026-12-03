# Morphological active contours

Install `.[skimage]`, open [morphological_contours.json](morphological_contours.json),
and run it. The two blocks start from the same small circle. Change it with the
**Edit starter circle** region editor and run again.

- **Fit region intensities** uses morphological Chan–Vese to separate the
  brighter ellipse from the surrounding background.
- **Grow to the edge stops** prepares an inverse-Gaussian-gradient image and
  expands the contour. Open the **edge_indicator** output to see where low
  values mark likely boundaries.

The saved circle has **0.5140 intersection over union** with the reference
mask. Both methods reach **0.9977** on this fixture after 24 steps. The
[independent reference](assets/truth.png) comes from the ellipse before blur
and added noise. The fixtures are original and use the repository's
[MIT license](../../../LICENSE).

[Fixture generator](build_example.py) · [Block documentation](../../../docs/scikit-image.md#morphological-active-contours)
