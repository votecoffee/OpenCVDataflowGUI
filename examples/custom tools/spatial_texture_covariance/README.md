# Spatial texture covariance

Open [normal_texture.json](normal_texture.json) and select **Run Once**.
The reference and sample have the same surface texture with a change in
light level and independent noise. The relative covariance distance is
**0.0152**. Open [defect_texture.json](defect_texture.json) to inspect a patch
whose texture turns across the original direction. Its distance is **1.3782**,
above the **0.15** limit. These are measurements on the supplied synthetic PNGs,
which are original fixtures covered by the repository license.

Each covariance block collects **1,440** complete 5 × 5 patches inside
the corresponding image region. The comparison measures relative L2 distance
between two 25 × 25 matrices. Centering each patch position across all samples
removes a uniform brightness offset from the measurement.

## Using the block

Choose window rows, window columns, and the pixel stride along each axis.
A mask or region admits a patch when every pixel in its footprint is selected.
The report shows the number of candidate and accepted patches, the stride,
the selected statistic, and the per-position means.

Output matrix axes enumerate patch pixels in column-major order. Choose
population covariance, sample covariance, or uncentered second moment.
You can wire an aligned monochrome imaginary image for complex covariance.
The block emits the real and imaginary parts as separate float64 images.
The complex calculation uses the Hermitian outer product
`(p − mean)(p − mean)ᴴ`. The optional result graphic shows matrix magnitude.

Patch work is batched and the output is capped at 256 × 256. The pinned
OpenCV 5.0.0 function left 22 entries in a prefilled 6 × 6 matrix unwritten on
a direct patch check. The block computes complete matrices from patch
samples and verifies them against independent products. [OpenCV covariance source](https://github.com/opencv/opencv_contrib/blob/5.0.0/modules/ximgproc/src/estimated_covariance.cpp)
