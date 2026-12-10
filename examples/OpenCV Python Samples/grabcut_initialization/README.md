# GrabCut with rectangles and labeled seeds

Open [grabcut_initialization.json](grabcut_initialization.json) in OpenCVDataflowGUI.

Run once and compare **Rectangle foreground** and **Guided foreground**. The rectangle branch initializes GrabCut around the green disk. The guided branch combines three editable shape masks into GrabCut classes. A rectangle supplies probable foreground, a small center region supplies definite foreground, and a corner patch supplies definite background. Unmarked pixels are probable background.

Select **Assemble GrabCut classes** for the seed preview. The two branches start separate fits with three iterations each. The source sample updates its live mask and models between edits. These saved branches let you edit the input regions and repeat each initialization independently.

Adapted from [OpenCV's grabcut.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/grabcut.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). Uses the original [synthetic segmentation fixture](../assets/README.md#segmentation-fixture).
