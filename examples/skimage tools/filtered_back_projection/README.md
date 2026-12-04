# Reconstruct a phantom with filtered back projection

Open [filtered_back_projection.json](filtered_back_projection.json) and
run the project. **Sample 180 projections** builds a sinogram from the
96 × 96 reference phantom. **Reconstruct with ramp filter** reads the
angles and support from that sinogram and recovers the source frame.

**Check phantom RMSE** compares raw reconstruction samples with the
reference inside the circular support. The saved ramp filter yields
an RMSE below 700 source sample units. Inspect the sinogram preview,
the reconstruction, and the comparison's absolute error map. Try
another filter to see how it changes the recovered boundaries.

The synthetic phantom and project were created by OpenCVDataflowGUI
contributors under the [MIT license](../../../LICENSE).
