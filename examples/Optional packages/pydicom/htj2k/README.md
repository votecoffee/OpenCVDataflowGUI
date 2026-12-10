# Assemble an HTJ2K Lossless MRI volume

Install `.[dicom-htj2k,simpleitk]` in the application environment. Open
[assemble_htj2k_volume.json](assemble_htj2k_volume.json) and choose **Run
Once**. The example assembles a signed 16-bit 64 × 56 × 2 MRI volume.
**Planes** maps the slices back to their original frame numbers, and
**Review the MRI slice** displays a plane in patient coordinates.

Open [assemble_htj2k_rpcl_volume.json](assemble_htj2k_rpcl_volume.json) for
the progressive transfer syntax. Its frames contain four resolution parts
in RPCL order and a tile-length table. The project assembles the complete
full-resolution volume.

The fixtures are reversible HTJ2K transcodes of the [two-frame PROTEAS
excerpt](../README.md). Each compressed frame occupies one DICOM fragment.
The samples and geometry are from Dimitra Flouri and contributors' P40
baseline MRI. Run [make_htj2k_fixture.py](../make_htj2k_fixture.py) with
the path to the OpenJPH 0.32.0 `ojph_compress` executable to recreate them.
Add `--rpcl` for the progressive fixture.
[Dataset](https://doi.org/10.5281/zenodo.23171182) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ·
[OpenJPH 0.32.0](https://github.com/aous72/OpenJPH/releases/tag/0.32.0).
