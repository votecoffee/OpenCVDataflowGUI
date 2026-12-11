# Rebuild a mask from its contour tree

Open [contour_tree_depth.json](contour_tree_depth.json) and click **Run**.
**Find the full contour tree** shows two outer boundaries, three holes, and one
island. The **Hierarchy** output gives each contour's parent, children, and
depth. Open the mask on each branch to see what a depth cutoff keeps.

| Branch | Deepest included boundary | Foreground pixels |
| --- | --- | ---: |
| Outer contours only | Outer shape | 38,637 |
| Include holes | First hole | 25,675 |
| Include islands | Island inside a hole | 29,152 |
| Full tree | Hole inside that island | 28,775 |

The full-tree raster reproduces the fixture pixel for pixel. Change **Mode**
to **Outline** for an edge-only view like the upstream trackbar. **Maximum
depth** controls the cutoff. The [original test mask](assets/fixture.png)
and the [probe coordinates](assets/truth.json) are MIT.

Adapted from [OpenCV's contour hierarchy sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/contours.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
