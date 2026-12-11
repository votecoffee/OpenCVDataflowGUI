# Light sensitivity

Open a project in OpenCVDataflowGUI and run once. Select the **Light
Sensitivity** block to review **Output / overlay** and **Output / angle_view**.
The block drops each used light from the same set of fitted observations and
reports the largest change in the estimated normal.

| Project | Expected result |
| --- | --- |
| [Balanced lights](balanced.json) | 2,728 assessed pixels and zero exceedances. |
| [Local light bias](local_bias.json) | All 323 pixels in the perturbation are above the 0.5° limit. Lamp 01 is the limiting light in the marked region. |
| [Missing light support](missing_light_support.json) | 880 pixels have only three usable lights. The overall decision is unavailable at 67.7% diagnostic coverage. |
| [Acquired Martine sphere](martine.json) | 3,247 of 3,249 pixels assessed. The 95th-percentile normal change is about 1.80° under the directional approximation. |

Green indicates a change within the configured limit. Magenta indicates an
exceedance, amber indicates fewer than four fitted lights, orange indicates
a failed omission, and gray indicates an unavailable baseline surface fit.
The angle view uses a fixed color scale from zero to twice the angle limit.
The report lists the limiting lights, including a separate tally for
exceedances. Incomplete pixels have no evaluated angle.

To review your own part, connect **maps** from a calibrated directional
**SimpleSurfaceEnhance** block. Set the angle limit and minimum examined
coverage for your application. This review measures the sensitivity of the
fit to individual observations. Use independent ground truth to evaluate
normal accuracy.

## Acquired source and license

Robin Bruneau, Baptiste Brument, Frederic Giraud, Bastian Sigrist, Sascha
Jecklin, Philipp Fürnstahl, Bjoern Menze and Lilian Calvet, *Martine*,
Harvard Dataverse version 2.0. The resampled Lambertian sphere view 00
captures and derived recipe are reused unchanged from the anchored relief
example. The underlying observations use the green channel, dark-frame
subtraction and nearest observed samples on a 0.6 mm orthographic grid.
[Dataset](https://doi.org/10.7910/DVN/2BEPEH) ·
[Publisher attribution](https://github.com/martine-benchmark/martine-dataset) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ·
[Source hashes and geometry](martine_provenance.json)

The generated examples and graph files use the [MIT license](LICENSE).
