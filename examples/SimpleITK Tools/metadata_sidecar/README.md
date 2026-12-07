# Restore medical metadata from a verified sidecar

Open [verified_mri.json](verified_mri.json) and run once. Both branches
read the same NIfTI image. **Inspect restored tags and geometry** shows
the metadata restored from the verified sidecar, including the generated
DICOM series UID and multiline provenance note. **Inspect native
NIfTI metadata** shows the ordinary header read. The volume preview
uses the verified branch.

To make a new pair, enable **Metadata sidecar** on **Write medical
image** and choose a new image filename. Keep the image and its
`<image filename>.sitk.json` sidecar together. Set **Metadata sidecar**
to **Require** on the reader. **Info** reports the image SHA-256 and
sidecar revision.
[Medical metadata persistence guide](../../../docs/simpleitk.md#save-and-restore-bound-medical-metadata).

The volume reuses the baseline **64 × 56 × 7** MRI crop from the
[paired DICOM example](../dicom_series/README.md). It preserves the
decoded voxel samples and physical grid. Its sidecar records the
generated series tags and a provenance note. The underlying PROTEAS
P40 data are by Dimitra Flouri and contributors, under **CC BY 4.0**.
[Dataset release](https://doi.org/10.5281/zenodo.23171182) ·
[License](https://creativecommons.org/licenses/by/4.0/).
