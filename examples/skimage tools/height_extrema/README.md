# Height-based peaks and basins

Install `.[skimage]`, open [height_extrema.json](height_extrema.json), and
run it. The 16-bit plate has bright rectangles and dark rectangles at
contrasts of 1,800, 2,400, and 3,600 intensity units from left to right.

Both branches use a cutoff of 2,400. H-maxima keeps the middle and right
bright plateaus, and H-minima keeps the middle and right dark plateaus.
The measurement blocks each count two components. The masks contain
108 peak pixels and 90 basin pixels on the saved inputs.

Adjust **Height** or **Depth** to change the accepted contrast. The synthetic
plate is original and uses the repository's [MIT license](../../../LICENSE).

[Fixture generator](build_example.py) · [Block documentation](../../../docs/scikit-image.md#height-based-extrema)
