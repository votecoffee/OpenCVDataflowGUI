# Read JPEG-LS Lossless MRI frames and volumes

Install `.[dicom-jpegls,simpleitk]` in the app environment. Open
[decode_jpegls_frame.json](decode_jpegls_frame.json) and choose **Run
Once**. The source reports **JPEG-LS Lossless** and emits the stored
signed samples. **Review the MRI slice** shows frame 2 at patient Z = 83 mm.
Set **Frame number** to 1 to preview the adjacent slice at 82 mm.

Open [assemble_jpegls_volume.json](assemble_jpegls_volume.json) to assemble
both frames into a 64 × 56 × 2 volume. **Planes** maps each output Z index
to its source frame. Both projects use the same input file.

This fixture is a lossless transcode of the [two-frame PROTEAS
excerpt](../README.md). The pixels and geometry come from Dimitra Flouri
and contributors' P40 baseline MRI. Reproduce it with
[make_jpegls_fixture.py](../make_jpegls_fixture.py) and python-gdcm 3.2.6.
[Dataset](https://doi.org/10.5281/zenodo.23171182) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).