# Read JPEG-LS MRI frames and volumes

Install `.[dicom-jpegls,simpleitk]` in the app environment. Open
[decode_jpegls_frame.json](decode_jpegls_frame.json) and choose **Run
Once**. The source reports **JPEG-LS Lossless** and emits the stored
signed samples. **Review the MRI slice** shows frame 2 at patient Z = 83 mm.
Set **Frame number** to 1 to preview the adjacent slice at 82 mm.

Open [assemble_jpegls_volume.json](assemble_jpegls_volume.json) to assemble
both frames into a 64 × 56 × 2 volume. **Planes** maps each output Z index
to its source frame. Both projects use the same input file.

Open [assemble_jpegls_near_volume.json](assemble_jpegls_near_volume.json) for
the Near-Lossless transfer syntax. The encoder used `NEAR=3`, which bounds
the absolute error in the reconstructed samples to three stored sample units.
The **Header** and **Planes** outputs report the declared compression history.

Both fixtures are transcodes of the [two-frame PROTEAS excerpt](../README.md).
The samples and geometry come from Dimitra Flouri and contributors' P40
baseline MRI. Recreate the lossless fixture with
[make_jpegls_fixture.py](../make_jpegls_fixture.py) and python-gdcm 3.2.6.
Use `--near-lossless` with pyjpegls 1.5.1 to recreate the other fixture.
The application decodes both formats through GDCM.
[Dataset](https://doi.org/10.5281/zenodo.23171182) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
