# Read JPEG 2000 Lossless MRI frames and volumes

Install `.[dicom-compression,simpleitk]` in the app environment.
Open [decode_jpeg2000_frame.json](decode_jpeg2000_frame.json) and choose
**Run Once**. The source reports **JPEG 2000 Image Compression (Lossless
Only)** and emits the stored signed samples. **Review the MRI slice** shows
frame 2 at patient Z = 83 mm. Set **Frame number** to 1 to view the adjacent
slice at 82 mm.

Open [assemble_jpeg2000_volume.json](assemble_jpeg2000_volume.json) to assemble
both frames into a 64 × 56 × 2 volume. **Planes** maps output Z indices to
the original frames.

The fixture is a reversible transcode of the [two-frame PROTEAS
excerpt](../README.md). The pixels and geometry are from Dimitra Flouri
and contributors' P40 baseline MRI. Recreate the fixture with
[make_jpeg2000_fixture.py](../make_jpeg2000_fixture.py) and python-gdcm 3.2.6.
[Dataset](https://doi.org/10.5281/zenodo.23171182) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
