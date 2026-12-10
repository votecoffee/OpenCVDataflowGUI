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

## Decode the lossless RLE version

Open [decode_rle_frame.json](decode_rle_frame.json) and choose **Run Once**.
Frame 2 previews the same 64 × 56 MRI slice at patient Z = 83 mm as the
native example. The **Header** output reports **RLE Lossless**. The
transcoded fixture retains the pixel values and selected-frame metadata.

```powershell
opencv-dataflow-api run "examples/Optional packages/pydicom/decode_rle_frame.json" --summary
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

## Assemble an MRI volume

Open [assemble_volume.json](assemble_volume.json) for native pixels or
[assemble_rle_volume.json](assemble_rle_volume.json) for the lossless RLE
version, then choose **Run Once**. Both open the same 64 × 56 × 2 volume with
1 mm spacing. **Planes** maps the two output planes to source frames 1 and 2
at patient Z = 82 and 83 mm. The review block shows the plane at Z = 83 mm.

```powershell
opencv-dataflow-api run "examples/Optional packages/pydicom/assemble_rle_volume.json" --summary
```

## Assemble a classic series as stored pixels

Open [assemble_stored_series.json](assemble_stored_series.json), choose
**Run Once**, and select **Review the middle MRI slice**. The inventory
selects the baseline seven-slice series. **Planes** shows which file
supplied each output Z index, and **Info** reports the stored-sample domain.
To review the follow-up volume, set the inventory's **Series uid** to the
other UID from **Catalog**.

```powershell
opencv-dataflow-api run "examples/Optional packages/pydicom/assemble_stored_series.json" --summary
```

See the [mixed native and RLE series](mixed_classic_series/README.md) for a
classic stack containing files in both transfer syntaxes.

See the [Enhanced concatenation example](enhanced_concatenation/README.md)
for an MRI volume assembled from two numbered parts.

The [JPEG-LS examples](jpeg_ls/README.md) and [JPEG 2000 examples](jpeg_2000/README.md)
preview one frame or assemble the same PROTEAS excerpt into a two-slice volume.
The [HTJ2K examples](htj2k/README.md) assemble the excerpt from standard and
progressive lossless files and from an irreversible transcode, using the
optional `dicom-htj2k` decoder.
The [JPEG Baseline examples](jpeg_baseline/README.md) assemble an 8-bit
monochrome MRI volume, review a color frame and assemble an RGB volume
in patient order.
The [JPEG Lossless examples](jpeg_lossless_sv1/README.md) assemble the
same MRI excerpt from first-order, predictor-4, and restart-coded JPEG files.
They also decode synthetic 8- and 16-bit interleaved RGB volumes back to
their original channel values.
The [native planar RGB examples](native_rgb/README.md) read uncompressed
8- and 16-bit color volumes and expose the RGB planes for OpenCV.
The [native YCbCr example](native_ycbcr/README.md) assembles compact
4:2:2 frames and converts them to RGB on the original patient grid.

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

| Fixture | SHA-256 |
| --- | --- |
| `p40_two_frame_excerpt.dcm` | `3a2bb332fde529aa06c44c62af069cc03f6c0cd9fa658894d684efd65419e485` |
| `p40_two_frame_rle.dcm` | `5f22dc65c5c9d16a99b589944d8b7d001774020882d2be413bbba58c6ef936b9` |

The RLE fixture uses the same CC BY 4.0 source pixels and generated frame
headers, with separate fixture series and SOP Instance UIDs.
Reproduce the RLE fixtures with [make_rle_fixture.py](make_rle_fixture.py)
and pydicom 3.0.2.
