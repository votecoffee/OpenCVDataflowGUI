# Compare all five global threshold modes

Open [threshold_modes.json](threshold_modes.json) in OpenCVDataflowGUI.

Run once and compare the five grayscale results at a cutoff of 110. Binary and inverse binary produce complementary masks. Truncate caps bright values at the cutoff. To zero suppresses values at or below the cutoff. Inverse to zero suppresses values above it.

The sample uses one threshold and mode trackbar. These branches show all five modes simultaneously. Choose a mode and set Value in its block, then rerun. Update every branch to compare them at another shared cutoff.

Adapted from [OpenCV's threshold.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/threshold/threshold.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement photograph is from the [VisA PCB collection and photo source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
