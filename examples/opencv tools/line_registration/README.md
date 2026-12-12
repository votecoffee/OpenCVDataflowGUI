# Registration from matched lines

Open [line_registration.json](line_registration.json) and select **Run Once**.
Open **Review line inliers → Results** to see the accepted and rejected
matches. **Warp Query to Train** shows the registered image on the Train
grid. **Transfer held-out marks** predicts the location of five small dots
that were excluded by the minimum line length.

The example warps an original synthetic plate, obscures part of it, and
adds two unrelated edges. The permissive matcher passes 24 candidates
to the fit. The fit accepts 21, rejects three, and transfers the five
marks with a maximum error of about **0.132 px**. The known warp and mark
locations are in [truth.json](assets/truth.json).

Connect **Match binary line descriptors** to **Register images from
matched lines**. The fit measures perpendicular distance from each
transferred segment endpoint to the corresponding line in the other
view. It can use partial or reversed segments. The output is a
Query-to-Train affine transform for **Warp affine** and **Transform image
points**. It also reports the inlier mask and residual for each match in
input order. [OpenCV line descriptors](https://docs.opencv.org/5.0/extra_modules/line_descriptor.html)

Start with well-separated lines in several directions. Parallel lines,
or lines meeting at one point, leave parts of the affine fit
undetermined. Three nondegenerate pairs can define a fit, and a rectangle
with two parallel families needs all four sides. Set the gate using both
the inlier count and the inlier fraction. Fits below either gate report
their diagnostics and withhold the transform.

The generator extends the original [binary line descriptor fixture](../line_descriptors/README.md)
with held-out marks. The images are covered by the repository license.
