# Compare gain, bias and gamma correction

Open [linear_and_gamma_correction.json](linear_and_gamma_correction.json) in OpenCVDataflowGUI.

Run once and compare **Absolute gain and bias** with **Gamma curve**. The linear branch uses gain 1.5 and bias −25 followed by absolute value and saturation, just as convertScaleAbs does. The gamma branch applies a power of 0.5 to normalized intensities. Enter Gamma 2 in this block because its exponent is the reciprocal of Gamma.

The upstream lookup table truncates fractional entries. Gamma correction in this graph rounds them to the nearest byte, with at most one intensity level of difference for the saved curve.

Adapted from [OpenCV's changing_contrast_brightness_image.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/changing_contrast_brightness_image/changing_contrast_brightness_image.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement image is the [bundled VisA PCB photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
