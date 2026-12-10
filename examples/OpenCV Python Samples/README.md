# OpenCV Python Samples

Saved projects that recreate selected examples from the official
[OpenCV 5.x Python sample tree](https://github.com/opencv/opencv/tree/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python).
Follow the [source inventory](inventory.md) and [roadmap issue](https://github.com/votecoffee/OpenCVDataflowGUI/issues/22)
for coverage and remaining work.

Open a project from its guide, run the graph, and open a block's **Results** tab
to inspect its image. The first projects run offline on the bundled
[VisA PCB photos](../assets/showcase/SOURCES.md#visa-pcb-photographs), which are
licensed CC BY 4.0. Each guide names the upstream source, substitute inputs
and how to reproduce the controls.

| Project | Result |
| --- | --- |
| [Canny edge detection](canny_detector/README.md) | Canny mask and original colors at detected edges. |
| [Grayscale histogram equalization](histogram_equalization/README.md) | Compare grayscale input and equalized output. |
| [HSV range thresholding](hsv_in_range/README.md) | Replay two photographs and threshold blue pixels in HSV. |
| [Weighted blend](weighted_blend/README.md) | Combine two images with a shared ticket and editable weights. |
| [Erosion and dilation](erosion_and_dilation/README.md) | Compare parallel morphology branches with independent kernels. |

All nine saved output images and masks were compared pixel for pixel with
direct OpenCV 5.0 calls, including both frames of the HSV replay.
