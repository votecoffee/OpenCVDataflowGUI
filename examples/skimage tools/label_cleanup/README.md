# Compact and clear label regions

Install the optional `.[skimage]` tools, open [label_cleanup.json](label_cleanup.json),
and run once. **Compact label IDs** maps foreground IDs 10, 900, and 60000 to
1, 2, and 3. Its forward and inverse outputs contain pairs of IDs.

**Clear border components** removes 128 pixels from label 1 and 16 pixels
from a border component of label 3. Its **removed labels** output records
that label 3 still has an interior ring. **Measure retained labels** reports
two regions, a 192-pixel rectangle and a 184-pixel ring.

The synthetic label plane is covered by the repository's [MIT license](../../../LICENSE).
[Fixture generator](build_example.py) · [Label utility contracts](../../../docs/scikit-image.md#sequential-relabeling-and-border-clearing)
