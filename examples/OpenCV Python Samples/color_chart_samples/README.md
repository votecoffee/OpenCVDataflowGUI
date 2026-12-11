# Detect a color chart and correct a separate image

Open a project and click **Run**. The synthetic captures simulate the same
camera color cast on a Macbeth chart and on a separate image with 12
independently chosen colors.

| Project | What to inspect |
| --- | --- |
| [Detect the Macbeth chart](detect_macbeth_chart.json) | Find one chart with the standard OpenCV detector. **Charts** shows the 24 measured RGB patches, normalized to [0, 1], in chart order. **Overlay** shows the detected boundary. |
| [Fit and apply a correction](fit_and_apply_ccm.json) | Fit a 3 × 3 model against OpenCV's Macbeth reference colors using CIEDE2000 and gamma 2.2. Inspect **Matrix** and **Statistics**, then compare the query image with its corrected output. |
| [Reuse a saved correction](reuse_ccm_profile.json) | Load the [native YAML model](assets/sample_ccm.yml) and apply it directly to the query. **Info** reports the profile filename and digest. |

To save a model from the fitting project, connect **Save color correction
model** to the fit block's **Model** output and choose a new `.yml` path.
OpenCV YAML, XML, and JSON FileStorage files can be exchanged with the app.
The fitting graph keeps the model in memory during an ordinary run.

The supplied profile and the live fit reduce the mean absolute error on
the 12 query swatches from about 20 to about 2 levels per 8-bit channel
against the original synthetic reference. Use chart captures from your
actual camera and lighting when teaching a correction for another setup.

Adapted from OpenCV's [Macbeth chart detection sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/macbeth_chart_detection.py)
and [color correction model sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/color_correction_model.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The projects use the standard native
detector and bundled offline images.

## Fixtures

The chart and query are original synthetic layouts distributed under the
repository's MIT license. The rendered chart uses OpenCV's MCC24 reference
values. Both captures use the same simulated linear-light channel mix and
gamma encoding. The profile is fitted to the chart, and the query supplies
different swatch values. Normalize YAML line endings to LF for its checksum.

| Asset | SHA-256 |
| --- | --- |
| [cast_macbeth.png](assets/cast_macbeth.png) | 927acff840747d949bb4445be733aa8884a2024c2e8beefe03d24a792e4ba5ab |
| [cast_query.png](assets/cast_query.png) | d325f4ea9a31e3a066eb7177580c1113376a711805d72fd8e9754ecf7b3d094f |
| [sample_ccm.yml](assets/sample_ccm.yml) | 45ee25cce08fcfa179389666342f6d91af8111db352b3eb297ea1f6002170c42 |
