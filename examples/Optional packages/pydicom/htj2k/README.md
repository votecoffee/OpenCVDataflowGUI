# Assemble an HTJ2K MRI volume

Install `.[dicom-htj2k,simpleitk]` in the application environment. Open
[assemble_htj2k_volume.json](assemble_htj2k_volume.json) and choose **Run
Once**. The example assembles a signed 16-bit 64 × 56 × 2 MRI volume.
**Planes** maps the slices back to their original frame numbers, and
**Review the MRI slice** displays a plane in patient coordinates.

Open [assemble_htj2k_rpcl_volume.json](assemble_htj2k_rpcl_volume.json) for
the progressive transfer syntax. Its frames contain four resolution parts
in RPCL order and a tile-length table. The project assembles the complete
full-resolution volume.

Open [assemble_htj2k_lossy_volume.json](assemble_htj2k_lossy_volume.json)
for the general HTJ2K transfer syntax with irreversible compression. The
decoded values differ from the original. The **Header** and **Planes**
outputs report the dataset's declared lossy compression history.

The fixtures are HTJ2K transcodes of the [two-frame PROTEAS
excerpt](../README.md). Each compressed frame occupies one DICOM fragment.
The samples and geometry are from Dimitra Flouri and contributors' P40
baseline MRI. Run [make_htj2k_fixture.py](../make_htj2k_fixture.py) with
the path to the OpenJPH 0.32.0 `ojph_compress` executable to recreate them.
Use `--rpcl` for the progressive fixture or `--lossy` for the irreversible fixture.
[Dataset](https://doi.org/10.5281/zenodo.23171182) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ·
[OpenJPH 0.32.0](https://github.com/aous72/OpenJPH/releases/tag/0.32.0).
