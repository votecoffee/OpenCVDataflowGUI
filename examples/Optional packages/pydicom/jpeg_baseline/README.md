# Assemble a JPEG Baseline MRI volume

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
