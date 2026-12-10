# Compare contour hulls

Open [convex_hulls.json](convex_hulls.json) in OpenCVDataflowGUI.

Run once and inspect **Contour and hull overlay**. The concave outline gives a visible gap between the measured outline and its hull across the notch. The ellipse's hull follows its outline closely.

The tutorial measures every detected outline. These two saved branches show representative items from the same ordered collection. Change the zero-based Item index on either hull block to inspect another outline. The Solidity output divides the contour area by its hull area.

Adapted from [OpenCV's hull_demo.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ShapeDescriptors/hull/hull_demo.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The [synthetic fixture](../assets/README.md) replaces the tutorial input.
