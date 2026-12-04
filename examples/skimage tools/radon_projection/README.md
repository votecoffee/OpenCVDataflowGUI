# Compare forward Radon projections

Open [radon_projection.json](radon_projection.json) and run the project.
Both branches project the same 96 × 96 phantom at 60 angles, spaced
3° apart. Inspect each branch's **Preview**, raw **Projection**, and
**Axes** outputs.

At 0° the detector profile is the source's column sums. At 90° it is
the row sums in reverse order. Each profile sums to 4,028,000 in the
source's intensity units. This fixture uses the same detector center for
both backends. Oblique projections can differ due to native interpolation.

The synthetic phantom and project were created by OpenCVDataflowGUI
contributors under the [MIT license](../../../LICENSE).
