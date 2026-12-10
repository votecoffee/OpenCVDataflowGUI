# Sharpen with a matrix mask

Open [matrix_mask_sharpen.json](matrix_mask_sharpen.json) in OpenCVDataflowGUI.

Run once and inspect **Filter2D sharpening** and **Manual-loop border**. The shared 3 × 3 kernel multiplies the center by five and subtracts its four immediate neighbors. Filter2D uses OpenCV's default reflected boundary. The second result keeps the identical interior and clears the outermost pixels, matching the tutorial's reference loop.

The saved crop is sized for the 480 × 320 PCB photograph. Update its width and height when using a different image size.

Adapted from [OpenCV's mat_mask_operations.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/core/mat_mask_operations/mat_mask_operations.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement image is the [bundled VisA PCB photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
