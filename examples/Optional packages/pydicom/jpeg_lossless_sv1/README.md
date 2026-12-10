# Assemble a first-order JPEG Lossless MRI

Install `.[dicom-compression,simpleitk]`, open
[assemble_jpeg_lossless_sv1_volume.json](assemble_jpeg_lossless_sv1_volume.json),
and run once. The volume reader decodes both frames and retains their
signed 16-bit sample values and patient positions. The review block
shows an axial slice. **Planes** maps each slice to its source frame.

Each compressed frame spans two DICOM fragments. Regenerate the fixture
with [make_jpeg_lossless_sv1_fixture.py](../make_jpeg_lossless_sv1_fixture.py),
pydicom 3.0.2 and GDCM 3.2.6. The source excerpt and its original stored
values are included [one directory up](../README.md).

The MRI data is from Dimitra Flouri and PROTEAS contributors under **CC BY 4.0**.
[Dataset release](https://doi.org/10.5281/zenodo.23171182) ·
[License](https://creativecommons.org/licenses/by/4.0/).

SHA-256 `39a8eb8982f8cd623d1f5ab03c18e1b46d8f191672016b77f4961a97f7b53dd4`
