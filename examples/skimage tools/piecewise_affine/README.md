# Piecewise affine registration

Open [piecewise_affine.json](piecewise_affine.json) and run the project. A
synthetic uint16 panel has four corner landmarks and one displaced center
landmark. **Register five landmarks** pulls the source onto a 106 × 86 target
grid and places the ring at target pixel `[52, 42]`.

The validity mask covers the 81 × 65 rectangle inside the target hull.
Outside it, the warped image uses the configured fill value of 2000.
**Replay fitted coordinates** applies the same float32 map pair through OpenCV
Remap using the same interpolation and fill. Both warped images match pixel
for pixel. The fit report includes their target frame and coverage.

The synthetic fixture and project were created by OpenCVDataflowGUI
contributors under the [MIT license](../../../LICENSE).
