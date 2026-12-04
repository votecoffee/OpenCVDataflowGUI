# Haar-like descriptors

Open [haar_like_descriptors.json](haar_like_descriptors.json) and press
**Run Once**. The left branch builds eight horizontal two-rectangle
features on a 24×16 patch. The right branch measures exactly the same
rectangles on the second patch by reusing the **Layout** output.

Inspect **Descriptor** to compare the two vectors. Every value on the
right is twice the corresponding value on the left because the right
ramp's slope is twice as large. **Feature index** selects one column
for the scalar **Value** output and the rectangle overlay. The overlay
uses blue for subtracted rectangles and orange for added rectangles.

The fixture was made for this project by OpenCVDataflowGUI contributors
and is distributed under the [MIT license](../../../LICENSE).
