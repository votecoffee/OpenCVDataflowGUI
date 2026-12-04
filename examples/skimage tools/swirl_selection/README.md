# Swirl a panel and carry its inspection region

Open [swirl_selection.json](swirl_selection.json) and run the project.
**Twist the panel** applies a radial twist and rotation to a 16-bit grid pattern.
**Carry the inspection area** uses Map X and Map Y to transfer the editable
source rectangle onto the warped feature. Select the last block to see its
drawn outline and exact binary mask.

Try changing **Strength**, **Radius**, or **Rotation Degrees** in the swirl
block. Both images use nearest-neighbor sampling and the same constant fill
in this example. The swirl's validity mask flags donor centers inside the
original source grid.

The synthetic panel and project were created by OpenCVDataflowGUI contributors
under the [MIT license](../../../LICENSE).
