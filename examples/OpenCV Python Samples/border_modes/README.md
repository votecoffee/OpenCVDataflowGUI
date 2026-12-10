# Compare constant and replicated borders

Open [border_modes.json](border_modes.json) in OpenCVDataflowGUI.

Run once to compare **Constant border** with **Replicated edge**. Each adds a 16-pixel border above and below and a 24-pixel border to the left and right, following the sample's five-percent rule for this 480 × 320 image. Both results are 528 × 352. The new top-left corner of the source is at (24, 16) in the result.

The sample alternates between modes by keypress and randomizes its constant color. The graph displays both modes together and uses a repeatable gray value of 54 for the constant fill. Edit Value or the four widths to explore.

Adapted from [OpenCV's copy_make_border.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ImgTrans/MakeBorder/copy_make_border.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement photograph is from the [VisA PCB collection and photo source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
