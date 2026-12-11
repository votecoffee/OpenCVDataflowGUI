# Compare N4 bias correction masks on a known MRI gain

Install the SimpleITK extra, open [compare_n4_masks.json](compare_n4_masks.json)
and click **Run**. Compare the original, biased, and corrected slice previews.
They share the same intensity display window. **Estimated gain** shows the
field from the positive-mask fit, and the filmstrip shows its corrected MRI.

An analytic multiplicative gain was applied to the original MRI. The graph
keeps the original as a review reference. Both fits read the biased volume.
The two branches use either all positive voxels or the positive voxels
selected by Otsu. Both fit at half resolution and evaluate the bias field at
full resolution before dividing the image by it.

| Case 001 replay | Fitting voxels on the shrunk grid | Spatial log-intensity error |
| --- | ---: | ---: |
| Before correction | — | 0.273 |
| N4 with positive mask | 7,225 | 0.095 |
| N4 with Otsu mask | 2,575 | 0.157 |

The error is the standard deviation of `log(test / original)` over voxels
where the original intensity exceeds 20. Subtracting the mean log ratio
removes the global intensity scale difference. The check measures recovery
of the imposed spatial gain in this case. The gain is `exp(0.42 x + 0.20 y)`,
where the X and Y image indices each span −1 to +1.

## Use the tool in another project

**Medical N4 bias correction** (`sitk.n4_bias_correction`) accepts a scalar
2D or 3D medical image, with an optional integer fit mask on its exact
physical grid. The mask selects samples for the fit. The result covers the
full source grid. Choose **Positive** or **Otsu** for the automatic mask, or
wire an explicit mask and choose **Nonzero** or one exact label. Use
**Shrink xyz** and **Iterations per level** to set the fitting resolution
and work. **Bias** is the estimated multiplicative field, **Fit mask**
shows the selected voxels, and **Info** reports the fit grid and convergence.

Adapted from the [official SimpleITK N4 example](https://simpleitk.readthedocs.io/en/latest/link_N4BiasFieldCorrection_docs.html).
The original MRI and the [gain-applied volume](assets/biased_mri.mha) use
the dataset's CC BY-SA 4.0 terms. The derived volume uses the original
Task04 Hippocampus geometry and the analytic gain above. [Dataset attribution and original hashes](../assets/msd_hippocampus/README.md)
