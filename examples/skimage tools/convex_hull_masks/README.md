# Convex hull masks

Install `.[skimage]`, open [convex_hull_masks.json](convex_hull_masks.json),
and run it. The left object is U-shaped. A smaller disconnected object
lies inside the U. A third object sits to the right.

| Method | Hull pixels | Added pixels |
| --- | --- | --- |
| Global hull | 3,519 | 2,457 |
| Per-object union | 2,389 | 1,327 |

The global hull spans the gap to the right-hand object. The per-object
union leaves that gap open. Its **Overlap** output marks 42 pixels where
the inner object's hull shares the U-shaped object's hull.

The silhouette is original synthetic data under the repository's
[MIT license](../../../LICENSE).

[Fixture generator](build_example.py) · [Block documentation](../../../docs/scikit-image.md#convex-hull-masks)
