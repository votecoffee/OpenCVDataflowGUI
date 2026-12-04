# Area closing and diameter filters

Open [component_attribute_filters.json](component_attribute_filters.json) and
press **Run Once**. The original 16-bit grayscale panel has a row of dark
features and a row of bright features. Each row has a 2×3 rectangle, a
4×4 square, and two one-pixel-wide streaks that measure 18 and 8 pixels long.

| Block | Expected result |
| --- | --- |
| Area closing, cutoff 19 pixels | Fills all four dark features. Its Changed mask contains 48 pixels. |
| Diameter closing, cutoff 8 pixels | Fills the two compact dark features and preserves both streaks. Its Changed mask contains 22 pixels. |
| Diameter opening, cutoff 8 pixels | Lowers the two compact bright features and preserves both streaks. Its Changed mask contains 22 pixels. |

The two closing blocks share the dark component tree. Diameter opening uses
the bright tree. Each block's **Info** output reports the changed pixel count
and tree reuse. The 8-pixel streaks show that diameter filtering preserves
features equal to the cutoff.

The fixture was made for this project by OpenCVDataflowGUI contributors and
is distributed under the [MIT license](../../../LICENSE).
