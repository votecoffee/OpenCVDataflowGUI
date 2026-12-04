# Signed Hessian determinant

Open [hessian_determinant.json](hessian_determinant.json) and press
**Run Once**. Both branches use sigma 4. A combined region exposes the centers of a
quadratic bowl and saddle so the boundaries between patches stay out of the
output. Derivatives still use the full source image.

| Branch | Bowl center | Saddle center |
| --- | --- | --- |
| Exact, Gaussian smoothing and finite differences | +2.235 × 10⁻⁸ | −2.235 × 10⁻⁸ |
| Approximate, box filters | +3.051 × 10⁻⁷ | −3.051 × 10⁻⁷ |

The **Response** output retains signed floating-point values. The
**Signed determinant** preview uses warm red for positive values, blue
for negative values, and gray at zero. Each preview uses its own display range.

The fixture was made for this project by OpenCVDataflowGUI contributors
and is distributed under the [MIT license](../../../LICENSE).
