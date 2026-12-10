# Normalized mean kernels with Filter2D

Open [filter2d_mean.json](filter2d_mean.json) in OpenCVDataflowGUI.

Run once and inspect the five results. The kernel widths are 3, 5, 7, 9 and 11, with equal weights summing to approximately 1. The larger kernels attenuate small traces and text more strongly. The original loops through the same widths in a timed window. The graph makes all five available for comparison and lets you inspect or edit each kernel matrix.

Adapted from [OpenCV's filter2D.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ImgTrans/Filter2D/filter2D.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement photograph is from the [VisA PCB collection and photo source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
