# Sources

The complete and detached cases use generated directional-light images
of an analytic surface with a known physical grid. They provide exact
height and footprint targets for software verification. The detached
case removes illumination observations in three columns.

The acquired case uses Robin Bruneau, Baptiste Brument, Frederic Giraud,
Bastian Sigrist, Sascha Jecklin, Philipp Fürnstahl, Bjoern Menze and
Lilian Calvet, *Martine*, Harvard Dataverse version 2.0. The source
calibration captures and derived case data are CC BY 4.0.
[Dataset DOI](https://doi.org/10.7910/DVN/2BEPEH) ·
[Publisher attribution and license](https://github.com/martine-benchmark/martine-dataset) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Twelve LED views of the Lambertian calibration sphere from camera view 00
were prepared in the earlier acquired sphere workflow by using the green
channel, sampling every six source pixels and subtracting the LEDs-off
frame. This example selects the middle sphere cap and maps the nearest
observed light-stack pixels onto a 0.6 mm grid using the registered fitted
sphere geometry. Unobserved cells do not receive fitted light samples.
The captured lighting supplies the normals. The fitted sphere supplies
grid placement, the center datum, and comparison heights. Retain those
shared dependencies when interpreting the error. The example provides
no independent physical gauge evidence.

The lower row of the project is a deterministic replay control on the
acquired data. It replaces columns 34–36 (zero-based) of each prepared
float image with NaN. The mask, light calibration, surviving codes,
0.6 mm grid, and fitted-sphere datum are shared with the original row.
The strip represents deliberately unavailable observations. To rebuild
the variant assets, run [build_relief_support_gap.py](../dev/build_relief_support_gap.py)
with the application Python environment.

See [the source checksums and fitted-sphere geometry](martine_provenance.json).
