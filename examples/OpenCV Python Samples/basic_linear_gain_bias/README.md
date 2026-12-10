# Linear contrast and brightness

Open [basic_linear_gain_bias.json](basic_linear_gain_bias.json) in OpenCVDataflowGUI.

Run once and compare the input and **Linear gain and bias**. The saved transform applies a gain of 2 and a bias of 24 independently to B, G and R, saturating pixels at 255. Edit the three diagonal weights and the last column of the matrix to set a different gain and bias.

The original prompts for a shared gain and bias and truncates fractional results in its per-pixel loop. The graph rounds integer results to nearest, so the saved whole-number settings produce the same pixels.

Adapted from [OpenCV's BasicLinearTransforms.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/changing_contrast_brightness_image/BasicLinearTransforms.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement image is the [bundled VisA PCB photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
