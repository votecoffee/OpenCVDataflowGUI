# Assemble JPEG Lossless volumes

## First-order prediction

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

## General JPEG Lossless with predictor 4

Open [assemble_jpeg_lossless_predictor4_volume.json](assemble_jpeg_lossless_predictor4_volume.json)
to read the same MRI planes using the general JPEG Lossless transfer
syntax (`.57`). The file uses predictor 4, which uses the left, above,
and upper-left samples. Rebuild it with
[make_jpeg_lossless_fixture.py](../make_jpeg_lossless_fixture.py).
The original MRI and its CC BY 4.0 attribution apply to both examples.

SHA-256 `9d1fafabd4a14032f99b8caf9d57b3e90d486de28b81abc1d3a738c53e251450`

## Restart every five rows

Open [assemble_jpeg_lossless_restarts_volume.json](assemble_jpeg_lossless_restarts_volume.json).
This fixture switches prediction back to its initial state every five
rows. Each 56-row frame has 11 restart markers, so the marker sequence
wraps and the final interval contains one row. The decoded sample values
and patient geometry match the original MRI excerpt.

Rebuild with [make_jpeg_lossless_fixture.py](../make_jpeg_lossless_fixture.py)
and the option `--restart-rows 5`. The same PROTEAS source and CC BY 4.0
attribution apply to this transcode.

SHA-256 `7e86871272cb28b074de13a772b7d591df6a38a4a8090eed94fe7ebffdefe6d3`

## RGB with first-order prediction

Open [review_rgb_jpeg_lossless_volume.json](review_rgb_jpeg_lossless_volume.json)
and run it once. **SimpleITK to OpenCV** displays the first patient-space
plane as RGB. **Info** reports stored RGB samples and **Planes** identifies
the source frame for each output slice.

This fixture uses the [synthetic native RGB charts](../native_rgb/README.md).
The transcode preserves their channel values in an interleaved JPEG
Lossless SV1 scan. Rebuild it with GDCM 3.2.6, pydicom 3.0.2 and
[make_jpeg_lossless_rgb_fixture.py](../make_jpeg_lossless_rgb_fixture.py).

SHA-256 `b23f53e8a103d046b5e869c266ddf35912cdfa202152ed4574d28078a72dd915`

## 16-bit RGB with predictor 4 and row restarts

Open [review_rgb16_jpeg_lossless_volume.json](review_rgb16_jpeg_lossless_volume.json)
and run it once. The volume reader restores the original RGB words on
the patient grid. The OpenCV bridge's **Info** output reports `uint16`.

This fixture reuses the [synthetic 16-bit native RGB ramps](../native_rgb/README.md)
and their private fixture SOP Class UID. It uses general JPEG Lossless,
predictor 4, and a restart every five rows. To rebuild it, run
[make_jpeg_lossless_rgb_fixture.py](../make_jpeg_lossless_rgb_fixture.py)
with `--rgb16`.

SHA-256 `21c68c067fcc64f2ec9e3e3df581fc563cccaf12dcfb299f0a3e214fcde89866`
