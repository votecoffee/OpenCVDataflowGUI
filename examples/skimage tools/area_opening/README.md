# Reuse one component tree for area opening

Install `.[skimage]`, open [area_opening.json](area_opening.json), and run it.
The 16-bit plate has bright features of 6, 12, 20, and 25 pixels. Both area
opening blocks share the same bright component tree.

| Minimum area | Lowered pixels | Features retained |
| --- | --- | --- |
| 12 | 6 | The 12-, 20-, and 25-pixel features. |
| 21 | 38 | The 25-pixel feature. |

The lowered pixels return to the surrounding plate intensity of 19,400.
Inspect **Changed** to see which pixels moved and **Info** to confirm tree
reuse. The 20-pixel feature is one pixel tall, so this example also shows
that area is measured independently of width and height.

The plate is original synthetic data under the repository's
[MIT license](../../../LICENSE).

[Fixture generator](build_example.py) · [Block documentation](../../../docs/scikit-image.md#component-trees-and-area-opening)
