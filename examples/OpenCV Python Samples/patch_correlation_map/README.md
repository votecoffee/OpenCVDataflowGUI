# Correlate a selected image patch

Open [patch_correlation_map.json](patch_correlation_map.json) in OpenCVDataflowGUI.

Run once and inspect **Correlation map**. The patch at (151, 110) becomes a template for normalized correlation-coefficient matching. Response pixels represent possible template top-left positions. The following blocks suppress values at or below 0.01 and normalize the retained response to an 8-bit display.

Change **Template crop** to replay a different selection. The tutorial uses mouse selection and advances through an image directory. This graph replays the saved crop on one supplied photograph.

Adapted from [OpenCV's mouse_and_match.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/mouse_and_match.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). Uses the bundled [VisA PCB photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
