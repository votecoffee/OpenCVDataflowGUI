# Unwrap a masked phase image

Open [phase_unwrap.json](phase_unwrap.json) and choose **Run**. The source TIFF
stores float32 phase in radians. The **Exclude circular shadow** region controls
which pixels can contribute to the solve. Inspect **Recover phase across wraps**
to see the smooth ramp, the binary validity mask, and sample counts. Resize
or move the circle to try a different shadow.

The output is float64 radians with NaN in the excluded circle. The displayed
color range adapts to the valid phase values. Each connected area has an unknown
whole-turn offset. The example can be checked against the smooth ramp in
[build_example.py](build_example.py) after accounting for that offset.

The synthetic fixture and project were created by OpenCVDataflowGUI contributors
and are covered by the [MIT license](../../../LICENSE).
