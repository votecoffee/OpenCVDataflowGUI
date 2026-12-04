# Color histogram matching

Open [histogram_matching.json](histogram_matching.json) and run the graph.
The two 16-bit color images depict the same synthetic scene with different
monotonic intensity responses in each color channel. **Match the reference
histograms** matches the channels independently and retains the input depth.

**Check matched image RMSE** compares the corrected image with the reference.
The expected RMSE for this fixture is zero. The Info output also reports the
number of input and reference pixels and the number of clipped components.

The synthetic images are provided by OpenCVDataflowGUI contributors under
the repository's MIT license. [build_example.py](build_example.py)
regenerates the project and fixtures in a fresh destination.
