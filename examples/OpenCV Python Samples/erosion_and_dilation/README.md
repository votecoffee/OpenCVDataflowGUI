# Erosion and dilation

Open [erosion_and_dilation.json](erosion_and_dilation.json) in OpenCVDataflowGUI.

Run once and compare **Erosion** and **Dilation**. Dark regions expand with erosion. bright regions expand with dilation. The branches use a 5 × 5 ellipse and a 7 × 7 diamond, respectively.

Choose the shape and odd width independently in each block. The original radius maps to width 2r + 1. Width 1 on each branch reproduces the sample's startup case.

Adapted from [OpenCV's morphology_1.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/erosion_dilatation/morphology_1.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). See the [VisA photographs and source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
