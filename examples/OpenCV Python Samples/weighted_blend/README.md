# Weighted blend

Open [weighted_blend.json](weighted_blend.json) in OpenCVDataflowGUI.

Run once and select **Weighted blend**. Two same-size PCB photos share a fixed ticket and each contribute 50 percent. In **Independent** mode, set **Alpha** and **Beta** separately and leave **Gamma** at zero for a blend without an intensity offset. Use [Crossfade mode](../image_preview_and_crossfade/README.md#crossfade-for-alignment-review) to set a single weight and derive the other as 1 minus Alpha.

Adapted from [OpenCV's adding_images.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/core/AddingImages/adding_images.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). See the [VisA photographs and source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
