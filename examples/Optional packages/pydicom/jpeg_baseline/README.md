# DICOM JPEG Baseline

## Assemble a monochrome MRI volume

Install `.[pydicom,simpleitk]` in the app environment. Open
[assemble_jpeg_baseline_volume.json](assemble_jpeg_baseline_volume.json)
and choose **Run Once**. The source decodes the two 8-bit monochrome JPEG
frames, each stored across two DICOM fragments. **Planes** maps the slices
back to the source frame numbers and reports their patient geometry.

This fixture converts the [two-frame PROTEAS excerpt](../README.md) to
8-bit stored samples by rounding division by four, then compresses it with
JPEG Baseline. The DICOM header records a rescale slope of 4 and the lossy
compression history. Recreate it with
[make_jpeg_baseline_fixture.py](../make_jpeg_baseline_fixture.py), pydicom
3.0.2 and Pillow 13.0.0.

The original MRI comes from Dimitra Flouri and PROTEAS contributors.
[Dataset](https://doi.org/10.5281/zenodo.23171182) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Review a color frame

Open [review_color_jpeg_baseline.json](review_color_jpeg_baseline.json) and run
it once. The decoder reads an unsigned 8-bit YCbCr 4:2:2 frame and outputs
an RGB vector image. **SimpleITK to OpenCV** exposes an RGB image for the
editor and OpenCV tools, with the original LPS grid in its metadata.

The 75 × 51 test chart is synthetic and contains no patient imagery. Rebuild
`color_swatches.dcm` with [make_color_swatches.py](make_color_swatches.py),
pydicom 3.0.2 and Pillow 13.0.0. Its SHA-256 is
`6b1593d2fb4874456fc9bd8f869d2531ef390506b5dc258d0ccd0e04d1b54f0a`.

## Assemble a color volume

Open [review_color_jpeg_baseline_volume.json](review_color_jpeg_baseline_volume.json)
and run it once. The two 4:2:2 frames are stored with the higher-Z plane first.
The volume sorts them by physical position and exposes the selected RGB plane
through **SimpleITK to OpenCV**. **Planes** lists source frames 2 and 1 for
output slices 0 and 1. The patient Z spacing is 2.5 mm.

Rebuild `color_swatches_volume.dcm` from the single-frame synthetic chart
with [make_color_volume.py](make_color_volume.py). It reuses the first
JPEG and adds a rotated JPEG. Each frame spans two DICOM fragments.
The fixture SHA-256 is
`561d95f8e419e06dd127010a3c4b8118e1052faf9041171c521e36d59300b96f`.
