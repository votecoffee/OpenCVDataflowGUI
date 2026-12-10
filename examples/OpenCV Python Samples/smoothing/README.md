# Compare four smoothing filters

Open [smoothing.json](smoothing.json) in OpenCVDataflowGUI.

Run once and compare the four branch results. Box blur averages neighboring pixels. Gaussian blur weights nearby pixels more heavily. Median blur takes the median in each channel. Bilateral filtering also weights pixels by color similarity.

The upstream demo sweeps odd window sizes in a timed slideshow. The graph starts at size 7, with inferred Gaussian sigma and bilateral color and space sigmas of 14 and 3.5. Change the sizes in the block parameters and rerun. For another comparable bilateral setting use color sigma twice the diameter and space sigma half the diameter.

Adapted from [OpenCV's smoothing.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/Smoothing/smoothing.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement photograph is from the [VisA PCB collection and photo source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
