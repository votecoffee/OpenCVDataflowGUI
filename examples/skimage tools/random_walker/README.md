# Random walker segmentation

Install `.[skimage]` and open [random_walker.json](random_walker.json).
Run once. **Edit class markers** supplies background ID 1 and foreground ID 2.
Use its existing seed editor to move the points, then run the project again.

**Segment from markers** emits the label plane. **Foreground probability**
selects the second probability plane, which corresponds to original ID 2.
Against [the independent mask](assets/truth.png), the saved foreground
has intersection over union of **0.9975** on the tested build.

The fixtures are original and use the repository's [MIT license](../../../LICENSE).
[Fixture generator](build_example.py) · [Random walker contract](../../../docs/scikit-image.md#random-walker-segmentation)
