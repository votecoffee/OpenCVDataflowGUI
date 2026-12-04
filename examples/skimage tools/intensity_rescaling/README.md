# Intensity rescaling with outliers

Open [intensity_rescaling.json](intensity_rescaling.json) and run the graph.
The 16-bit input contains a horizontal intensity ramp with a dark row at zero
and a hot row at 65,535. **Stretch full image range** uses the extrema of
the entire image. **Stretch the middle 96%** uses the 2nd and 98th
percentiles. Both write an 8-bit image.

Inspect each block's **Info** output for the bounds and clipping counts.
The percentile bounds are **10,080 and 17,840**. They give the interior
ramp nearly the entire 8-bit range. Full-range scaling places the entire
interior ramp between output levels **39 and 70**.

The synthetic image is provided by OpenCVDataflowGUI contributors under the
repository's MIT license. [build_example.py](build_example.py) regenerates
the project and fixture in a fresh destination.
