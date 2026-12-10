# Padded DFT magnitude spectrum

Open [fourier_magnitude.json](fourier_magnitude.json) in OpenCVDataflowGUI.

Run once and select **Optimal DFT**. Its centered magnitude preview shows the logarithm of one plus the magnitude, scaled for display. The recorded 477 × 317 crop is zero-padded to 480 × 320. The conversion before the DFT preserves the original stored sample values in float32.

The spectrum retains complex coefficients in native ordering. Centering and log scaling apply to the preview. The even padded dimensions match the original tutorial's quadrant-swap display.

Adapted from [OpenCV's discrete_fourier_transform.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/core/discrete_fourier_transform/discrete_fourier_transform.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement image is the [bundled VisA PCB photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
