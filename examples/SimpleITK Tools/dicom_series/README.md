# Read paired DICOM MRI series

Open [paired_series.json](paired_series.json) and run once. Both source
blocks read the same folder. Each selects a different Series Instance UID
and builds a **64 × 56 × 7** SimpleITK volume. The filmstrip shows
each axial preview under its own ticket.

![Baseline MRI on the left and follow-up MRI on the right](paired-series-preview.png)

The reconstructed volumes have origin **[116, −123, 82] mm** in LPS coordinates
and **1 mm** spacing in all three directions. The filenames and instance
numbers decrease as Z increases. In **Slices**, index zero comes from
`baseline-07.dcm` or `followup-07.dcm`. Each row reports its position
and header tags, including the requested series-description tag.

To try series discovery, clear **Series UID** on either source and run
again. **Info** lists both UIDs and the source asks for a selection.
Restore the UID and run to view the volume. A wired **Series UID** also
selects the stack and takes precedence over the parameter.
[DICOM series reader guide](../../../docs/simpleitk.md#read-a-dicom-series).

## Dataset and derived files

The voxel samples come from the baseline and first follow-up T1c
[PROTEAS P40 crops](../proteas_benchmark/README.md) by Dimitra Flouri
and the PROTEAS contributors, licensed **CC BY 4.0**. Each series takes
a 64 × 56 × 7 crop at index **[16, 18, 24]** of the corresponding
bundled NIfTI and keeps its sample values and physical grid. The example
encodes the cropped voxels as classic DICOM using generated UIDs and
headers. The paired preview uses windowed axial slices from the reconstructed
volumes, enlarged for display. Exact hashes of the DICOM fixtures are in
[sources.json](sources.json).
[PROTEAS release](https://doi.org/10.5281/zenodo.23171182) ·
[License](https://creativecommons.org/licenses/by/4.0/).
