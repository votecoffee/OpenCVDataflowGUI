# Harris and Shi–Tomasi response comparison

Open [the saved project](harris_shi_tomasi_comparison.json) and run once.
The two branches use the same grayscale PCB image, a 3 × 3 neighborhood,
and a 3-pixel derivative aperture. Harris uses OpenCV's native
`cornerHarris` calculation for the tutorial's eigenvalue-based formula.
Shi–Tomasi uses `cornerMinEigenVal`.

Each response is available as a raw float image and as a view normalized
to 0–100. The **Quality cutoff** blocks retain pixels strictly above 50
by default. Open each mask or overlay in **Results**. Change the
**Scalar** in one or both cutoff blocks to explore the effect of threshold
changes on the same image.

The output counts measure pixels above the cutoff. Adjacent pixels from a
single physical corner can each contribute to the count. The overlays mark up
to 2,000 selected pixels per branch.

Recreated from the [OpenCV generic corner detector sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/TrackingMotion/generic_corner_detector/cornerDetector_Demo.py).

The [VisA PCB2 photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs)
is used under CC BY 4.0. The OpenCV tutorial is
[Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
