# Roberts cross on an image and volume slices

Install the SimpleITK and scikit-image extras, then open
[roberts_edges.json](roberts_edges.json) and run. The XY branch filters a
synthetic volume slice by slice. A separate branch extracts the center XY
slice first and applies the image block. **Check XY parity** verifies
that the two routes produce the same result, with an expected RMSE of zero.

The XZ branch computes the signed negative diagonal. Its preview uses a
slice normal to the source Y axis. To inspect YZ planes instead, set the
plane to **yz** and preview axis to **x**.

The synthetic volume is provided by OpenCVDataflowGUI contributors under
the repository's MIT license. [build_example.py](build_example.py)
regenerates the project and fixture in a fresh destination.
