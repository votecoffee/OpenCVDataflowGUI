# Round-trip a real OpenCV lens calibration

Open [project.json](project.json) and select **Run once**. The starting fit uses
ten OpenCV chessboard photographs. The graph loads the YAML profile, encodes it
as XML in memory, and reloads it. Two branches undistort the same held-out
photograph with the original and restored profiles.

**Require identical corrected pixels** should report a maximum absolute error
of **0**. Select either undistortion block to inspect the corrected photo.
**Reload the XML profile → Fit report** retains all ten fitted board poses and
their per-view reprojection errors. **Info** contains the XML digest, target
dimensions, and grid points.

The saved project runs offline and emits XML text in the graph. To export a
file, set **Path** on **Encode calibration as XML** to a new `.xml`, `.yml`,
or `.json` destination. The file extension selects the encoding.
See the [FileStorage block contract](../../../docs/vision-3d.md#exchange-fitted-pinhole-calibration).

## Source and reproduction

The photograph `left14.jpg` and the ten fit captures are from OpenCV's
[pinned sample data](https://github.com/opencv/opencv/tree/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/data).
The photograph is bundled byte-for-byte under the
[OpenCV Apache-2.0 license](assets/LICENSE-OpenCV.txt). The fit uses the
9 × 6 inner-corner grid with one board interval as the target unit.
[Provenance](provenance.json) records the input hashes, fit RMS, and an independent
line-straightness measurement on the held-out checkerboard rows and columns.
That residual drops from 0.612 px to 0.082 px after correction.

This workflow adapts the OpenCV
[FileStorage serialization sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/core/file_input_output/file_input_output.py)
to the scalar and matrix fields of a pinhole profile. Copy the complete example
folder to run it elsewhere. To reproduce the fit, place the pinned captures
listed in the provenance record in a folder and run the builder with the
application Python.

```powershell
python "examples/OpenCV Python Samples/calibration_storage_roundtrip/build_example.py" --captures path-to-pinned-files
```
