# Expand and join label planes

Install the optional `.[skimage]` tools, open
[label_expansion_join.json](label_expansion_join.json), and run once.
Two seeds with IDs 7 and 62000 expand up to six units. Row spacing is
two units and column spacing is one, so the shapes reach three rows
and six columns from their seeds. The added mask identifies 107 new pixels.
The midpoint at row 29, column 36 is an exact tie, assigned to ID 7 on
the tested SciPy build.

**Join expanded seeds with bands** combines the grown labels with bands 501
and 55000. Each seed crosses both bands. The two band areas outside the
grown seeds also form joined regions, so the measurement block reports **six**
foreground IDs. The two mapping outputs recover the IDs in each source.
The fixtures share a pixel grid and use the explicit **Pixel grid** setting
because they are loaded from separate files.

The synthetic label planes use the repository's [MIT license](../../../LICENSE).
[Fixture generator](build_example.py) · [Label contracts](../../../docs/scikit-image.md#label-expansion-and-segmentation-join)
