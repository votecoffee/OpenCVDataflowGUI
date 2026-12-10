# Affine warp and rotation

Open [affine_warp_rotate.json](affine_warp_rotate.json) in OpenCVDataflowGUI.

Run once and compare **Warp image** with **Rotate and scale**. **Three point pairs** solves the source-to-target transform from editable pixel coordinates. The saved pairs come from the upstream formulas for this 480 × 320 input. The second warp rotates by −50° and scales by 0.6 around pixel (240, 160), keeping the same output canvas.

Select either image block's Geometry output to examine the output-to-input mapping. To adapt the graph to another input size, update both point lists and the rotation center.

Adapted from [OpenCV's Geometric_Transforms_Demo.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ImgTrans/warp_affine/Geometric_Transforms_Demo.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement photograph comes from the [VisA PCB photo source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
