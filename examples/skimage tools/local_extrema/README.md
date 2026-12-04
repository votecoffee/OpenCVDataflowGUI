# Local maxima and minima

Install `.[skimage]`, open [local_extrema.json](local_extrema.json), and run
it. The synthetic chart has two bright plateaus touching at a corner and
two dark plateaus arranged the same way. A third plateau of each type
touches the image border.

| Saved settings | Qualifying pixels per block |
| --- | --- |
| 4 neighbors, borders included | 66 |
| 8 neighbors, borders excluded | 24 |

The 8-neighbor setting compares values across the diagonal, which leaves
one of the two interior plateaus in each pair. Turn **Allow borders** on
for that branch to see 42 qualifying pixels, including the edge plateau.
Inspect **Points** for the coordinates of the selected pixels.

The 16-bit chart is original synthetic data under the repository's
[MIT license](../../../LICENSE).

[Fixture generator](build_example.py) · [Block documentation](../../../docs/scikit-image.md#local-maxima-and-minima)
