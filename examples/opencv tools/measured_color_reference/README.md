# Camera color correction with measured references

Open [measured_color_reference.json](measured_color_reference.json) and
select **Run Once**. The two fits use the same simulated camera chart.
One uses CIELAB under D50; the other uses linear Adobe RGB (1998).
Both correct a separate image of six colors absent from the fit. Compare
their Results with the [expected holdout colors](assets/holdout_reference.png).

| Six held-out colors | Mean ΔE00 |
| --- | ---: |
| Simulated camera before correction | 7.83 |
| D50 Lab reference fit | 0.18 |
| Linear Adobe RGB reference fit | 0.18 |

The fixture simulates measurements. The generator uses a known camera
channel cast and generates the references by independent color-space
conversion. Both reference files list the patches in reverse order to
exercise the ID join. The fit reports the reference encoding, illuminant,
observer, fingerprint, and the IDs of retained and excluded patches.

To use a measured file, connect **Load measured color reference** to
**Fit color correction model**. A `color_reference_v1` JSON file has
`encoding`, `patch_ids`, and `values` fields. Chart detection uses
string IDs `"1"` through the patch count in native chart order.
A `color_patch_samples_v1` input can supply named `patch_ids` and
normalized camera `rgb` rows. Plain reference lists use sample order
and the block's **Reference Encoding**.

| Encoding | Triplets and white point |
| --- | --- |
| `lab_d50_2`, `lab_d65_2` | CIELAB L* from 0 to 100 and signed a*, b*, D50 or D65 with the 2° observer |
| `adobe_rgb`, `linear_adobe_rgb` | Adobe RGB (1998) values in [0, 1], D65, encoded or linear |
| `rec2020`, `linear_rec2020` | BT.2020 values in [0, 1], D65, encoded or linear |
| `srgb`, `linear_srgb` | sRGB values in [0, 1], D65, encoded or linear |

The model targets sRGB. **Preserve** keeps converted reference values
outside sRGB in the fit and reports their patch IDs. **Reject** stops
the fit when a retained patch is outside the sRGB gamut. Application
clips the corrected display channels to their output range.
[OpenCV color correction](https://docs.opencv.org/5.0/main_modules/ccm.html)
[Color-space conversion formulas](https://www.w3.org/TR/css-color/#color-conversion-code)
