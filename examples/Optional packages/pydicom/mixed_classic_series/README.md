# Assemble a mixed native and RLE DICOM series

Install `.[pydicom,simpleitk]` in the application environment. Open
[assemble_mixed_series.json](assemble_mixed_series.json) and choose **Run
Once**. The reader assembles a 64 × 56 × 3 volume on the patient grid.
Select **Review the middle MRI slice** to view the result.

The **Planes** output lists `baseline-06.dcm`, `baseline-05.dcm` and
`baseline-04.dcm` in physical Z order. The first two use RLE Lossless.
The third uses Implicit VR Little Endian. All three retain the original
stored voxel values.

The pixels and physical geometry come from Flouri and the PROTEAS
contributors' P40 baseline MRI. This example reuses three neighboring
files from the [bundled classic series](<../../../SimpleITK Tools/dicom_series/README.md>).
The fixture assigns new series and SOP Instance UIDs and transcodes two
files with [make_rle_fixture.py](../make_rle_fixture.py).
[Dataset](https://doi.org/10.5281/zenodo.23171182) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).