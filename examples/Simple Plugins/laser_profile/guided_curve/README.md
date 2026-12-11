# Guided curved stripe

Open either project and run once. Choose **Output / overlay** for a
source-aligned review, **Output / chart** for camera-axis depth along the
guide, or **Cloud / cloud** for the native Flyaround.

| Project | Expected result |
| --- | --- |
| [Full curve](full_curve.json) | 606 of 606 calibrated stations, including where the stripe reverses its direction in the image. |
| [Gaps and echo](gaps_and_echo.json) | 500 of 606 calibrated stations. The 49 missing and 57 competing stations have no measured cloud points. |

Use **Teach stripe guide…** after running the source. Click a path close
to the stripe and check that the amber search band isolates it. Choose
**Stage guide**, then **Apply** in the inspector. Gaps remain visible.

The images and camera and laser calibration are generated from known
geometry. They demonstrate source-pixel mapping and calibrated projection.
