# Remove small objects and fill small holes

Install `.[skimage]`, open [size_cleanup.json](size_cleanup.json), and run it.
Both branches use an inclusive cutoff of four pixels. Inspect **removed**
and **filled** to compare the edits.

| Connectivity | Removed object pixels | Filled hole pixels |
| --- | --- | --- |
| 4 neighbors | 12 | 12 |
| 8 neighbors | 4 | 4 |

An isolated 2×2 square qualifies in either branch. The diagonally touching
pairs qualify only in the 4-neighbor branch, where each square is counted
on its own. The larger hole and the notch connected to the outside remain
open. The binary plate is original synthetic data under the repository's
[MIT license](../../../LICENSE).

[Fixture generator](build_example.py) · [Block documentation](../../../docs/scikit-image.md#small-object-removal-and-hole-filling)
