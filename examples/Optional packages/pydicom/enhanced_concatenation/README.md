# Assemble an Enhanced DICOM concatenation

Install `.[pydicom,simpleitk]` in the app environment. Open
[assemble_concatenation.json](assemble_concatenation.json) and choose
**Run Once**. The inventory reports one Concatenation UID. The reader
assembles a 64 × 56 × 2 volume with patient Z positions at 82 and 83 mm.
Select the review block to see the slice at patient Z = 83 mm.

**Planes** lists `part_b.dcm` first and `part_a.dcm` second, in physical
Z order. Each file supplies one frame. The first part is native and the
second part uses lossless RLE.

The pixels and geometry come from the PROTEAS P40 MRI baseline by
Dimitra Flouri and contributors. This fixture splits the
[generated two-frame excerpt](../README.md) into numbered parts and
retains its source SOP Instance UID. Reproduce the split with
[make_rle_fixture.py](../make_rle_fixture.py).
[Dataset](https://doi.org/10.5281/zenodo.23171182) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).