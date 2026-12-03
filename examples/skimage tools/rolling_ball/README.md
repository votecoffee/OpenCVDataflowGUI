# Rolling-ball background subtraction

Install the optional `.[skimage]` tools and open [rolling_ball.json](rolling_ball.json).
Run once and compare **Threshold raw image** with **Threshold corrected image**.
The raw threshold selects bright background along with the three spots. The
corrected threshold selects the 243 spot pixels.

Select **Estimate uneven background** to inspect the signed residual (`image`),
the float64 `background`, and the `valid_mask`. The node thumbnail shows the
8-bit residual magnitude. The graph applies its threshold to the original 16-bit
intensity units carried by the float64 residual.

The original fixture uses a 128 × 96 plane of `12000 + 11*x + 9*y`. The
three disks add 3000 intensity units within radii 5, 6 and 4 pixels centered
at (38, 29), (84, 55) and (97, 23). The background estimate stays within 35
intensity units of the known plane for this fixture. The generated image and
graph are covered by the repository's [MIT license](../../../LICENSE).

[Block contract](../../../docs/scikit-image.md#rolling-ball-background-subtraction)
· [Fixture generator](build_example.py)
