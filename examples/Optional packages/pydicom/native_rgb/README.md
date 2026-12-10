# Review a native planar RGB volume

Install `.[pydicom,simpleitk]` in the app environment and open
[review_native_rgb_volume.json](review_native_rgb_volume.json). Run once
and use **SimpleITK to OpenCV** to see an RGB ramp at the first patient-space
slice. To see the other ramp, change **Slice index** to 1 and apply the
configuration. **Info** records the native planar layout and the patient
grid, and **Planes** identifies the source frame for each slice.

The 75 × 51 × 2 fixture uses generated channel values, one plane per color
per frame, and two synthetic patient positions. It contains no patient
imagery. Rebuild `native_planar_rgb_volume.dcm` with NumPy, pydicom 3.0.2,
and [make_native_rgb_fixture.py](make_native_rgb_fixture.py). The script
reuses the synthetic geometry from the JPEG Baseline volume example.

SHA-256 `ff419d03bc432a4797ceadd3fb6b38fbc7248c283b2e1b22a3763ff342d40dc4`
