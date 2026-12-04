# Map a Gaussian pyramid measurement to the source image

Open [gaussian_pyramid.json](gaussian_pyramid.json) and run the project.
The 97 × 65 panel builds four levels at a nominal downscale of 1.6.
**Threshold level 2** selects the 39 × 26 image directly from the pyramid
port. **Measure the centroid** finds the centered rectangle.

The level 2 centroid is `[19, 12.5]`. **Map centroid to level 0** uses its
payload to recover `[48, 32]` in source pixels. Inspect **Read level
coordinates** to see the per-axis scale and half-pixel offsets. The
selected level stays attached to the measurement.

The synthetic panel and project were created by OpenCVDataflowGUI
contributors under the [MIT license](../../../LICENSE).
