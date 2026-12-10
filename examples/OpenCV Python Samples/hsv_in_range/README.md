# HSV range thresholding

Open [hsv_in_range.json](hsv_in_range.json) in OpenCVDataflowGUI.

Use **Run all** to replay two photos. Select **Blue in range** to see the binary mask for the latest image. Pixels within the inclusive HSV bounds [95, 70, 55] and [135, 255, 255] are white.

The upstream sample reads a camera and couples six sliders. The project applies the same HSV conversion and mask to each recorded image, with editable lower and upper lists. The 8-bit OpenCV hue scale runs from 0 to 179.

Adapted from [OpenCV's threshold_inRange.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/threshold_inRange/threshold_inRange.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). See the [VisA photographs and source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
