# Inspect DICOM headers and frames with pydicom

Install the optional package in the application environment from the repository
root.

```powershell
python -m pip install ".[pydicom]"
```

Add **Optional packages → pydicom → Inspect DICOM header and frame**
(`input.pydicom_header`). Select a local DICOM Part 10 image file and choose
the one-based **Frame number**. **Maximum header MiB** limits how far the
metadata parser can read or seek. The block stops before the pixel elements.
Whole-dataset deflate is outside this header read mode. [pydicom read API](https://pydicom.github.io/pydicom/stable/reference/generated/pydicom.filereader.dcmread.html).

| Output | Contents |
| --- | --- |
| **Header** | SOP, study, series and reference-frame UIDs when present, transfer syntax, frame count and stored sample layout. |
| **Frame** | Selected position and orientation, row/column spacing, slice spacing and thickness, declared rescale and window values, and available stack or time indices. |

**Frame** records each reported field's provenance as `per_frame`, `shared` or
`dataset`. The source checks SOP identity against the file meta, validates
the requested frame and rejects conflicting shared and per-frame macros on
that selection. Absent values are omitted. Rescale and window values are
reported as declared metadata. Patient names, patient IDs and arbitrary
private tags are outside the output field list. Instance UIDs can still
identify a study. [DICOM functional groups](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.16.html).

Try the [PROTEAS comparison](<../examples/Optional packages/pydicom/README.md>).
For pixel input from a classic single-frame series, use
[Read DICOM series](simpleitk.md#read-a-dicom-series).
