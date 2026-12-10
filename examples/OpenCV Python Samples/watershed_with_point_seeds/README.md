# Watershed with editable seeds

Open [watershed_with_point_seeds.json](watershed_with_point_seeds.json) in OpenCVDataflowGUI.

Run once and inspect **Point markers** and the **Watershed** preview. The marker block assigns foreground labels 2 and 3 to the two drawn objects. A one-pixel inset background ring supplies label 1. Unmarked pixels start at zero. Watershed boundaries are −1 in Labels.

Open the seed editor to move the points and rerun. This graph displays region labels and boundaries separately, with a dedicated preview in place of the sample's blended display.

Adapted from [OpenCV's watershed.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/watershed.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). Uses the original [synthetic segmentation fixture](../assets/README.md#segmentation-fixture).
