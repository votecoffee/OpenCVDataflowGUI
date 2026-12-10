# Compare template matching methods

Open [template_matching_methods.json](template_matching_methods.json) in OpenCVDataflowGUI.

Run once and inspect each method's **Response** and **Location** outputs. Both squared-difference modes select the minimum. The other modes select the maximum. Raw score retains the native response value at that position. The overlays mark the selected placement on the grayscale search image.

All branches use the same 56 × 48 PCB patch. A seventh branch restricts squared difference to a circular mask in template coordinates. Edit the crop and mask to explore the effect of selecting different pixels. The original selects methods with a trackbar. This graph runs the comparisons side by side using grayscale response maps.

Adapted from [OpenCV's match_template.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/match_template/match_template.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). Uses the bundled [VisA PCB photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
