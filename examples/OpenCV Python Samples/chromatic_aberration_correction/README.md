# Correct chromatic aberration from OpenCV calibration

Both projects load the same [native OpenCV YAML model](assets/fringe_calibration.yml) and
correct the blue and red fringes around the edges of a synthetic plate.
The model describes how the channels expand and contract across the frame
relative to green. Green defines the unchanged output grid.

| Project | Before correction |
| --- | --- |
| [16-bit BGR](correct_bgr.json) | Inspect the loaded color image. |
| [16-bit RGGB Bayer](correct_rggb.json) | Inspect **Before correction (bilinear BGR)**. The correction block receives the original single-channel mosaic and uses the explicit RGGB pattern. |

Open either project and click **Run**. Open the corrected frame in the
filmstrip or select the correction block's **Results**. **Valid mask**
marks pixels with supported source samples. The Bayer mask also excludes
the synthesized demosaicing border. Both corrected outputs keep uint16 BGR
samples. To reproduce the sample's file export, connect **Save image** to
the correction block and choose a new `.png` path.

The supplied calibration applies to the full 240 × 160 fixture grid.
Use a model fitted to the camera and its lens settings when substituting a
real capture. For Bayer, choose the tile that starts at the input grid's
top-left pixel. See the [calibration and support contract](../../../docs/chromatic-aberration.md).

Adapted from [OpenCV's chromatic aberration correction sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/chromatic_aberration_correction.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).

## Fixtures

These original synthetic assets are distributed under this repository's MIT
license. The color fixture applies opposite affine magnification to blue and
red around the frame center. The Bayer fixture samples that same image on an
RGGB color filter array and stores it as a single-channel 16-bit PNG.

For the YAML checksum, normalize line endings to LF.

| Asset | SHA-256 |
| --- | --- |
| [fringed_bgr16.png](assets/fringed_bgr16.png) | d045c1417b56b17f854407a46960db05dc39271ec7f570c889bf174b44123c98 |
| [fringed_rggb16.png](assets/fringed_rggb16.png) | ade565a9f199e13a9fd6cc030f6bbb396dc1391c411f522eaeac35c1c24c6648 |
| [fringe_calibration.yml](assets/fringe_calibration.yml) | aa04a203498a5f5efc27a2c05c8ea99e15d6a5a84234b7dcea477c242e08d39f |
