# Distance and nearest edge labels

Open [labeled_edge_distance.json](labeled_edge_distance.json) in OpenCVDataflowGUI.

Run once and compare **Canny edge seeds** with **Labeled distance transform**. The graph starts with Canny thresholds of 60 and 180. Nonzero edge pixels are seeds for OpenCV's 5 × 5 L2 distance transform. Inspect Distance for float pixel distances and Labels for the nearest connected edge component. Selected mask highlights label 1.

The source sample blends labels with the source image. The saved graph keeps distances, labels and the selected mask available separately.

Adapted from [OpenCV's distrans.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/distrans.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). Uses the original [synthetic segmentation fixture](../assets/README.md#segmentation-fixture).
