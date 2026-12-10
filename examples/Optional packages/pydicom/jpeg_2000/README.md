# Read JPEG 2000 MRI frames and volumes

Install `.[dicom-compression,simpleitk]` in the app environment.
Open [decode_jpeg2000_frame.json](decode_jpeg2000_frame.json) and choose
**Run Once**. The source reports **JPEG 2000 Image Compression (Lossless
Only)** and emits the stored signed samples. **Review the MRI slice** shows
frame 2 at patient Z = 83 mm. Set **Frame number** to 1 to view the adjacent
slice at 82 mm.

Open [assemble_jpeg2000_volume.json](assemble_jpeg2000_volume.json) to assemble
both frames into a 64 × 56 × 2 volume. **Planes** maps output Z indices to
the original frames.

Open [assemble_tiled_jpeg2000_volume.json](assemble_tiled_jpeg2000_volume.json)
to read the same two slices from a 3 × 3 tile grid per slice, including
partial tiles at the right and bottom. The reconstructed volume has the same
samples and patient grid.

Open [assemble_jpeg2000_tile_parts.json](assemble_jpeg2000_tile_parts.json)
to read the tiled volume with four resolution parts per tile. Each slice
contains 36 tile parts and reconstructs the same MRI data.

Open [assemble_jpeg2000_quality_layers.json](assemble_jpeg2000_quality_layers.json)
to read the volume when each tile has two preview layers and a lossless final
layer. The reader uses all layers and reconstructs the original stored values.

Open [assemble_jpeg2000_lossy_volume.json](assemble_jpeg2000_lossy_volume.json)
to read the general JPEG 2000 transfer syntax with irreversible compression.
The **Header** and **Planes** outputs contain the declared lossy compression
history. The decoded values differ from the original MRI values.

The fixtures are transcodes of the [two-frame PROTEAS
excerpt](../README.md). The pixels and geometry are from Dimitra Flouri
and contributors' P40 baseline MRI. Run
[make_jpeg2000_fixture.py](../make_jpeg2000_fixture.py) with python-gdcm 3.2.6
to recreate the single-tile fixture. For the tiled fixture, pass
`--opj-compress /path/to/opj_compress` using OpenJPEG 2.5.4. Add
`--tile-parts` to generate the multipart fixture. Pass both `--tile-parts`
and `--quality-layers` to generate the three-layer fixture. Pass
`--lossy` with `--opj-compress` to generate the irreversible fixture.
[OpenJPEG release](https://github.com/uclouvain/openjpeg/releases/tag/v2.5.4) ·
[Dataset](https://doi.org/10.5281/zenodo.23171182) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
