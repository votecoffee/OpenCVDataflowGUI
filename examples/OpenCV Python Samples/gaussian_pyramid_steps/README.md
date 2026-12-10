# Gaussian pyramid steps

Open [gaussian_pyramid_steps.json](gaussian_pyramid_steps.json) in OpenCVDataflowGUI.

Run once. **Double original** is 960 × 640. **Half size** and **Quarter size** are 240 × 160 and 120 × 80. **Upsample half size** returns to 480 × 320, and **Upsample quarter size** produces 240 × 160. Compare the upsampled images with the corresponding original or downsampled result to see which details were lost when the input was reduced.

The tutorial changes the active image via keys. This graph exposes those saved up/down sequences together. The even-sized fixture matches the tutorial's explicit doubling and integer-halving sizes.

Adapted from [OpenCV's pyramids.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/Pyramids/pyramids.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement photograph comes from the [VisA PCB photo source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
