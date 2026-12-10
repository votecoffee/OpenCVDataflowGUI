# Inventory DICOM series, inspect headers and decode frames

## Compare classic and multi-frame headers

Install `.[pydicom]` in the application environment. Open
[compare_headers.json](compare_headers.json) and choose **Run Once**.
Inspect the **Header** and **Frame** outputs on each block.

| Block | Frame | Patient Z | Position source | Pixel spacing source |
| --- | ---: | ---: | --- | --- |
| Inspect classic baseline slice | 1 of 1 | 82 mm | Dataset | Dataset |
| Inspect the second frame | 2 of 2 | 83 mm | Per-frame group | Shared group |

Both report 56 rows by 64 columns and signed 16-bit stored samples.
Change **Frame number** on the second block to 1 to inspect the other
position, 82 mm.

```powershell
opencv-dataflow-api run "examples/Optional packages/pydicom/compare_headers.json" --summary --report dicom-headers-report.json
```

## Decode the second MRI frame

Install `.[pydicom,simpleitk]` and open [decode_frame.json](decode_frame.json).
Choose **Run Once** and select **Review the MRI slice** to see the preview.
The source reports a 64 × 56 × 1 image, patient Z = 83 mm and the original
signed pixel values. Changing **Frame number** to 1 moves the plane to Z = 82 mm.

```powershell
opencv-dataflow-api run "examples/Optional packages/pydicom/decode_frame.json" --summary --report dicom-frame-report.json
```

## Inventory and select a series

Install `.[pydicom,simpleitk]` and open [inventory_series.json](inventory_series.json).
Choose **Run Once**. The **Catalog** output lists two series with seven
image instances each. The configured baseline Series Instance UID is wired
to **Read the selected MRI series**. Select **Review the middle MRI slice**
to see a plane from the loaded volume. To switch to the follow-up scan, copy
the other UID from **Catalog** into the inventory's **Series uid** and run again.

```powershell
opencv-dataflow-api run "examples/Optional packages/pydicom/inventory_series.json" --summary --report dicom-inventory-report.json
```

## Attribution and fixture

The MRI examples use the PROTEAS P40 baseline and first follow-up scans by
Dimitra Flouri and contributors under **CC BY 4.0**. The classic example reuses
`baseline-07.dcm` from the [bundled DICOM series](<../../SimpleITK Tools/dicom_series/README.md>).
The two-frame excerpt places the pixel bytes of `baseline-07.dcm` and
`baseline-06.dcm` in that order, with shared pixel measures and orientation
and a patient position for each frame. Its generated Enhanced MR header is a
fixture for inspecting those functional groups.
[Dataset release](https://doi.org/10.5281/zenodo.23171182) ·
[License](https://creativecommons.org/licenses/by/4.0/) ·
[Inspector guide](../../../docs/pydicom-headers.md).

The excerpt's SHA-256 is
`3a2bb332fde529aa06c44c62af069cc03f6c0cd9fa658894d684efd65419e485`.
