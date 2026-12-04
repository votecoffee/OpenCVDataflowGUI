# Volume gradients on a calibrated ramp

Install the SimpleITK and scikit-image extras, then open
[volume_gradients.json](volume_gradients.json) and run. All three branches
operate on the same rotated scalar volume with spacings of 0.5, 1.25, and
2 physical units along X, Y, and Z.

**Sobel physical magnitude** uses the RMS convention and exposes the three
signed components. Away from borders, the left half has slopes **0, −3, 4**
and the right half has slopes **2, −3, 4** per physical unit. The expected
RMS magnitudes are about **2.89** and **3.11**. **Scharr signed X** and
**Prewitt signed Y** show two component responses directly. Each branch
includes a center-slice viewer.

The synthetic volume is provided by OpenCVDataflowGUI contributors under the
repository's MIT license. [build_example.py](build_example.py) regenerates
the project and volume in a fresh destination.
