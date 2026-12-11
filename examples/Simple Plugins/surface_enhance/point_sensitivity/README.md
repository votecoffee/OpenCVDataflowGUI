# Point-light sensitivity

Run a project and select **Review sensitivity to a missing light**. The Results
overlay shows stable regions in green, excursions in magenta, and missing
baseline fits in gray. Use **Output / angle_view** to see the magnitude of each
orientation change. The **limiting_light** values are one-based indices into
the lamp IDs in the report.

| Example | What to look for |
| --- | --- |
| [Balanced](balanced.json) | A generated surface with consistent observations across the calibrated lamps. |
| [Local lamp bias](local_bias.json) | A 4.5% increase to one lamp over a known rectangle. |
| [Missing XYZ](missing_xyz.json) | Missing coordinates in the same rectangle leave a distinct, unassessable region. |
| [Martine sphere](martine.json) | Acquired images and registered sphere geometry. Review the actual spatial dependence on individual lamps. |

For a new inspection, connect **maps** and **fit_geometry** from the same
point-light SurfaceEnhance block. The report records the calibration checksum.
The check holds XYZ fixed while varying the used lamp observations.

The Martine case uses the Lambertian sphere view 00 by Robin Bruneau,
Baptiste Brument, Frederic Giraud, Bastian Sigrist, Sascha Jecklin, Philipp
Fürnstahl, Bjoern Menze and Lilian Calvet. The input reuses 12 lamps across
three rings, samples the green channel every six source pixels, subtracts
the LEDs-off exposure and preserves clipped observations. The registered
coordinates come from intersecting camera rays with the publisher's fitted
sphere scaled to the 60.5 mm nominal diameter. This case measures fit
sensitivity with those coordinates held fixed. Independent surface accuracy
remains open. [Martine dataset](https://doi.org/10.7910/DVN/2BEPEH) ·
[CC BY 4.0 dataset license](assets/martine/LICENSE).

Generated inputs and example graphs use the [MIT license](LICENSE).
