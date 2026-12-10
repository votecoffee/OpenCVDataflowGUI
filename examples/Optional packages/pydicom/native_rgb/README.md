# Review native planar RGB volumes

## 8-bit RGB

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

## 16-bit RGB

Open [review_native_rgb16_volume.json](review_native_rgb16_volume.json)
and run once. The saved ramps include channel detail between 8-bit levels.
The bridge's **Info** output reports `uint16` and the RGB plane is available
for downstream OpenCV tools. The DICOM **Info** output reports 16 stored bits.

The same generator builds `native_planar_rgb16_volume.dcm` with a private
synthetic SOP Class UID. The standard Multi-frame True Color Secondary
Capture IOD is limited to 8-bit samples. [DICOM True Color Secondary Capture](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_A.8.5.4.html).

SHA-256 `6f2bd70473c138c2f1aadc78c4c05fe9ef3a7f68c90051e6e43d7b5cbe41716e`
