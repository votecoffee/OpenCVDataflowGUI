# Canny edge detection

Open [canny_detector.json](canny_detector.json) in OpenCVDataflowGUI.

Run once and inspect **Color at detected edges**. PCB colors appear wherever the Canny mask is white. Select **Canny edges** to inspect the mask.

Edit Low and High together and rerun. The original trackbar sets High to three times Low. The project saves 40 and 120. Set both to zero for the sample's startup threshold. Both use grayscale, a 3 × 3 box blur and aperture 3.

Adapted from [OpenCV's CannyDetector_Demo.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ImgTrans/canny_detector/CannyDetector_Demo.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). See the [VisA photographs and source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
