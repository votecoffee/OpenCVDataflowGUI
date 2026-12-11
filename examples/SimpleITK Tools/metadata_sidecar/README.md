# Restore medical metadata from a verified sidecar

Open [verified_mri.json](verified_mri.json) and run once. Both branches
read the same NIfTI image. **Inspect restored tags and geometry** shows
the metadata restored from the verified sidecar, including the generated
DICOM series UID and multiline provenance note. **Inspect native
NIfTI metadata** shows the ordinary header read. Both branches read
identical voxel values. The filmstrip previews the verified volume.

![Axial slice of the verified PROTEAS MRI crop](verified-preview.png)

Use [export_mri_pair.json](export_mri_pair.json) to create a new pair.
Save a working copy in your output folder and run it once. It writes
`restored-mri.nii.gz` and its sidecar next to that working copy. For
another export, set **Path** to a fresh filename. In your own graph,
enable **Metadata sidecar** on **Write medical image**. Keep the image and its
`<image filename>.sitk.json` sidecar together. Set **Metadata sidecar**
to **Require** on the reader. **Info** reports the image SHA-256 and
sidecar revision.
[Medical metadata persistence guide](../../../docs/simpleitk.md#save-and-restore-bound-medical-metadata).

The example uses the baseline [PROTEAS P40 MRI](../proteas_benchmark/README.md)
by Dimitra Flouri and the PROTEAS contributors, under **CC BY 4.0**.
The **64 × 56 × 7** crop starts at voxel **[16, 18, 24]** of the bundled
baseline T1c. It preserves those voxel values and the physical grid.
Its sidecar includes generated series tags and a provenance note.
The windowed preview is derived from the same crop and carries the
same license.
[Dataset release](https://doi.org/10.5281/zenodo.23171182) ·
[License](https://creativecommons.org/licenses/by/4.0/).
