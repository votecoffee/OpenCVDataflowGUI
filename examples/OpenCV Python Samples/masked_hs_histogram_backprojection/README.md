# Masked hue–saturation histogram backprojection

Open [the saved project](masked_hs_histogram_backprojection.json) and run once.
**Teach color from seed** uses fixed-range, eight-connected flood fill on the
BGR image. With the saved point and tolerances, it selects 1,494 pixels for
training. Edit **Seed x**, **Seed y**, or the color tolerances to sample a
different connected patch.

**Masked H/S histogram** measures the selected pixels in HSV, using 30 hue
bins and 32 saturation bins. Its result plot places hue on the horizontal
axis and saturation on the vertical axis. **Backproject onto full PCB**
normalizes the histogram to 0–255 and looks up the corresponding bin for
every pixel in the whole image. Bright values mark frequently observed
color pairs. The backprojection is a color similarity preview.

The **Mask** wire goes to the histogram so it limits the training sample.
To restrict where the learned distribution is applied, connect a separate
mask or region to the **Histogram backprojection** block as well.

Recreated from the [OpenCV masked backprojection sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/Histograms_Matching/back_projection/calcBackProject_Demo2.py).

The PCB2 photographs are from the [VisA dataset](https://registry.opendata.aws/visa/) under CC BY 4.0. See [source credits and preparation](../../assets/showcase/SOURCES.md#visa-pcb-photographs). The OpenCV tutorial is
[Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
