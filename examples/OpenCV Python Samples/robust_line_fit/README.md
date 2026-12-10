# Robust line fitting with outliers

Open [the saved project](robust_line_fit.json) and run once. This fixed
synthetic fixture contains 70 noisy line samples and 30 outliers. The cyan
line is the known reference. White dots are noisy samples and red dots are
outliers. The red channel encodes one full-intensity pixel per observation;
the graph reads only these centers.

The six parallel **Fit Shape** blocks each use one OpenCV estimator:
L2, L1, L12, Fair, Welsch, or Huber. Open their overlays in **Results** to
compare the green fitted lines. Each fit emits its origin, direction,
endpoints, and RMSE. The result graphics can be wired to other overlays.

The fixture's true axis is 16.13° clockwise. Welsch is about 2.2° away,
while L2 is about 19.1° away. The displayed RMSE includes all 100 points.
Change **Line distance** or the convergence settings to explore alternatives.

Adapted from the [OpenCV robust line-fitting sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/fitline.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The observations are deterministic.
