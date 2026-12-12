# Retina tone mapping

Open [retina_tonemap.json](retina_tonemap.json) and select **Run Once**.
Compare **Linear byte conversion** with **Retina local adaptation** in
their Results tabs. Both process the same 16-bit plate with two marked
features, one in shadow and one in bright light.

| Measurement | Linear byte conversion | Retina |
| --- | ---: | ---: |
| Shadow mark to background, in byte levels | 6 | 7 |
| Bright mark to background, in byte levels | 80 | 49 |
| Pixels at 0 or 255 | 0 | 0 |
| Adjacent pixel steps of 5 levels or more in clean windows | 0 | 0 |

The marks and clean windows are recorded in [truth.json](assets/truth.json).
This test measures how the tone mapper redistributes contrast on the
fixture. Its clean-window check measures a simple edge threshold.

The block uses OpenCV's single-frame `Retina.applyFastToneMapping` and
exposes its two adaptation sensitivities and color sampling. It accepts
8-bit, 16-bit and nonnegative floating-point grayscale, BGR and RGB
images. Integers use their full-scale value as working white. Float
images use 1.0 or their peak, whichever is larger. The output is an
8-bit display image on the original pixel grid. A connected mask or
region controls where the adapted bytes are written. Outside it, the
block writes the linear conversion using the same working white point.
[OpenCV Retina API](https://docs.opencv.org/5.0/extra_modules/classcv_1_1bioinspired_1_1Retina.html)

The plate is an original synthetic fixture covered by the repository
license. `build_example.py` regenerates the plate and project.
