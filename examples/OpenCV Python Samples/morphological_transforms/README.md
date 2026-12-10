# Opening, closing, gradient and hats

Open [morphological_transforms.json](morphological_transforms.json) in OpenCVDataflowGUI.

Run once and compare the five outputs. Opening and closing combine erosion and dilation in different orders. Gradient shows the difference between dilation and erosion. Top hat subtracts the opening from the input. Black hat subtracts the input from the closing.

The graph starts with an 11 × 11 ellipse for every branch. Use Shape and Kernel to reproduce the sample's switchable structuring element and odd size. A slider radius r in the sample corresponds to a width of 2r + 1.

Adapted from [OpenCV's morphology_2.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/opening_closing_hats/morphology_2.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). Uses the original [synthetic segmentation fixture](../assets/README.md#segmentation-fixture).
