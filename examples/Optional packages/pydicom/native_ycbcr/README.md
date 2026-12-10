# Review a native YCbCr volume

Install `.[pydicom,simpleitk]` and open
[review_native_ybr422_volume.json](review_native_ybr422_volume.json).
Run once and open **SimpleITK to OpenCV** to see the first patient-space
plane as RGB. Change **Slice index** to 1 and apply the configuration to
see the second plane. **Info** identifies the source as `YBR_FULL_422`
and reports the RGB output on its LPS grid. **Planes** maps each output
slice to its source frame.

The 76 × 51 × 2 fixture contains two synthetic color ramps. Distinct luma
values and shared chroma within each pixel pair make row and channel-order
errors visible. Rebuild it with NumPy, pydicom 3.0.2 and
[make_native_ybr422_fixture.py](make_native_ybr422_fixture.py).
The generator reuses the synthetic geometry from the native RGB example.

SHA-256 `283dec06e8ed89b5e4c18496ab023db2d439dedd61d9dc3bbabcffec71137110`
