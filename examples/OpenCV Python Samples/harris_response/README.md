# Harris corner response

Open [harris_response.json](harris_response.json) in OpenCVDataflowGUI.

Run once and select **Harris response**. The float output retains positive corner response and negative edge response. **Preview** normalizes the response to 8-bit. **Bright response mask** selects preview values above 200. The source tutorial draws rings from a floating normalized response. This graph shows the thresholded 8-bit mask alongside the raw and display outputs. Edit Value to adjust the cutoff.

Adapted from [OpenCV's cornerHarris_Demo.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/TrackingMotion/harris_detector/cornerHarris_Demo.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). This project uses the [VisA PCB photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
