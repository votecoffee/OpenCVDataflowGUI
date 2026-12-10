# Refine corners to subpixel coordinates

Open [subpixel_corners.json](subpixel_corners.json) in OpenCVDataflowGUI.

Run once. Inspect Points on **Seed corners** and **Refined corners** to compare the same ten positions in order. The refinement uses a 5 × 5 half-window, zero zone (−1, −1), up to 40 iterations and epsilon 0.001, as in the tutorial. The seed block shows an overlay. The refined coordinates are available as numeric results.

Adapted from [OpenCV's cornerSubPix_Demo.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/TrackingMotion/corner_subpixels/cornerSubPix_Demo.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). This project uses the [VisA PCB photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
