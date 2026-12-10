# Inventory and read DICOM images with pydicom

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

## Inventory a DICOM directory

Add **Optional packages → pydicom → Inventory DICOM image series**
(`input.pydicom_inventory`). Set **Directory** and run with **Series uid**
blank to list the Series Instance UIDs in **Catalog**. The scan examines
regular files in that folder regardless of extension and skips subfolders
and links. It reads a small set of Part 10 header fields before pixel data.
**Maximum entries** applies to all directory entries. **Maximum header MiB**
limits the metadata parser's offsets for each file.
[DICOM General Series Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_c.7.3.html#sect_C.7.3.1).

The catalog reports image instance and declared frame counts separately and
lists any Concatenation UIDs in the series.
Rejected headers have a count and up to 32 example filenames and reasons.
A series is selectable when its instances identify one study and their SOP
Instance UIDs are unique across the scan. Copy a Series Instance UID into
**Series uid** to emit that UID and a **Selected** member list in filename
order. The member list can contain both single-frame and multi-frame files.
The inventory does not check pixel availability or geometry, and filenames
and identifiers can still identify a study.

For a classic stack, wire **Series uid** into **Read DICOM series** and set
both blocks to the same folder. The reader uses its own geometry checks and
determines the physical slice order. The
[PROTEAS inventory example](<../examples/Optional packages/pydicom/inventory_series.json>)
runs this workflow with two available MRI series. Wire **Selected** to
**Assemble a classic DICOM series** when the graph needs to retain
the original integer voxel values.

## Decode a frame into SimpleITK

Install `.[pydicom,simpleitk]` and add **Optional packages → pydicom →
Decode DICOM frame** (`input.pydicom_frame`). Select a
Part 10 file and set the one-based **Frame number**. The block checks the
declared pixel layout and reads the requested frame. **Maximum frame MiB**
bounds the decoded byte count separately from the metadata read limit.

The **Image** output is a SimpleITK image with one Z plane on the
patient's LPS grid. Origin is the first voxel center, X follows increasing
columns and Y follows increasing rows. The **Frame** output includes the
grid, reference-frame UID when present and the source of Z spacing. The block
uses positive **Spacing Between Slices** when supplied and a reported 1 mm
singleton spacing otherwise. **Slice Thickness** remains separate metadata.
Wire monochrome images to **Review a medical volume plane** or to a compatible
SimpleITK tool. [DICOM image plane attributes](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html).

The frame preserves signed or unsigned MONOCHROME1/2 samples with the
declared bit depth. Rescale and window tags remain metadata, and MONOCHROME1
values retain their stored polarity.

| Transfer syntax | Sample layout |
| --- | --- |
| Implicit VR Little Endian, Explicit VR Little Endian, or Explicit VR Big Endian | Native 8-, 16-, or 32-bit monochrome integers, unsigned RGB with 8 stored bits in bytes or 9–16 stored bits in words, and unsigned 8-bit YBR_FULL or YBR_FULL_422 |
| RLE Lossless | Encapsulated 8- or 16-bit monochrome integers |
| JPEG Baseline | Encapsulated unsigned 8-bit monochrome or RGB and YBR_FULL_422 color images with Pillow |
| JPEG Lossless and JPEG Lossless SV1 | Encapsulated signed or unsigned monochrome samples, or unsigned RGB, with 8 stored bits in bytes or 9–16 stored bits in words. Uses the optional GDCM backend. |
| JPEG-LS Lossless | Encapsulated 8-bit or 9–16-bit monochrome precision with the optional GDCM backend |
| JPEG-LS Near-Lossless | Encapsulated 8-bit or 9–16-bit monochrome precision with the optional GDCM backend and a bounded `NEAR` parameter |
| JPEG 2000 Lossless | Encapsulated 8-bit or 9–16-bit monochrome precision in a reversible Part 1 codestream with the optional GDCM backend |
| JPEG 2000 | Encapsulated 8-bit or 9–16-bit monochrome precision in a reversible or irreversible Part 1 codestream with the optional GDCM backend |
| HTJ2K Lossless | Encapsulated 8-bit or 9–16-bit monochrome precision in a reversible Part 15 codestream with the optional pylibjpeg-openjpeg backend |
| HTJ2K | Encapsulated 8-bit or 9–16-bit monochrome precision in a reversible or irreversible Part 15 codestream with the optional pylibjpeg-openjpeg backend |

Native color readers accept unsigned RGB with Planar Configuration 0
(interleaved) or 1 (separate channels per frame). They check the complete
Pixel Data length, including even-length padding, and support big-endian
byte and word storage. For 9–16 stored bits, the reader emits UInt16
components without scaling the samples. It masks unused high bits when
the declared precision is less than 16. **Frame** or **Info** reports
`sample_domain: stored`, the source Planar Configuration, and bit depth.
Use **SimpleITK to OpenCV** with **Component mode** set to **rgb** to
inspect a plane at its stored precision.
[Native planar RGB example](<../examples/Optional packages/pydicom/native_rgb/README.md>) ·
[DICOM pixel layout and endianness](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_8.2.html) ·
[DICOM bit-depth fields](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.3.3.html).

Native `YBR_FULL` accepts both interleaved and planar channels. Native
`YBR_FULL_422` requires even Columns and Planar Configuration 0. Each
horizontal pair shares Cb and Cr. The reader validates the compact two-byte
per pixel length and expands the pair within its original row. Both
layouts are converted to full-range 8-bit RGB one plane at a time, and
decoded byte limits account for all three RGB components. **Frame** or
**Info** reports `sample_domain: decoded_rgb` and identifies the source
photometric interpretation.
[Native YCbCr example](<../examples/Optional packages/pydicom/native_ycbcr/README.md>) ·
[DICOM YCbCr layout](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.3.html) ·
[pydicom decoder](https://pydicom.github.io/pydicom/stable/reference/generated/pydicom.pixels.decoders.base.Decoder.html).

For RLE, the block checks item boundaries and Basic or Extended Offset
Tables when present. It skips the encoded bytes of other frames. **Maximum
encoded MiB** limits the selected fragment before the block reads it. Each
run must fit the declared row and the decoded segments must fill the frame
before pydicom decodes it. The reader handles up to 65,536 frames per RLE
instance.
[DICOM RLE encoding](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_8.2.2.html) ·
[pydicom RLE decoder](https://pydicom.github.io/pydicom/3.0/reference/generated/pydicom.pixels.decoders.RLELosslessDecoder.html).

JPEG Baseline (`1.2.840.10008.1.2.4.50`) uses the Pillow backend already in
the app. Install `.[pydicom,simpleitk]` for the DICOM readers. This profile
supports unsigned 8-bit `MONOCHROME1` and `MONOCHROME2` images with one
sequential scan and 1 × 1 component sampling. The reader checks
dimensions, quantization and Huffman table references, and the scan boundary
before decoding. It preserves the decoded sample polarity and reports
declared lossy compression history.

For color frames and stacks, the readers accept `RGB` with 4:4:4 sampling
and `YBR_FULL_422` with 4:4:4, 4:2:2 or 4:2:0 sampling. Color requires
Planar Configuration 0 and a single interleaved sequential scan. The
codestream's component IDs and any JFIF or Adobe markers must agree with
the DICOM color declaration. Pillow decodes the image to an 8-bit RGB vector.
**Header → Stored samples**, where available, preserves the original color
declaration. **Frame** or **Info** reports `sample_domain: decoded_rgb` and
identifies the source and decoded photometric interpretations. To preview
a plane or process it in OpenCV, connect **SimpleITK to OpenCV** and set
**Component mode** to **rgb**.

[JPEG Baseline MRI example](<../examples/Optional packages/pydicom/jpeg_baseline/README.md>) ·
[Color frame example](<../examples/Optional packages/pydicom/jpeg_baseline/review_color_jpeg_baseline.json>) ·
[Color volume example](<../examples/Optional packages/pydicom/jpeg_baseline/review_color_jpeg_baseline_volume.json>) ·
[DICOM JPEG pixel layouts](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_8.2.html) ·
[DICOM JPEG transfer syntaxes](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_A.4.1.html).

**JPEG Lossless** (`1.2.840.10008.1.2.4.57`) and **JPEG Lossless SV1**
(`1.2.840.10008.1.2.4.70`) use the optional GDCM backend. Install
`.[dicom-compression,simpleitk]`. The frame, volume, classic
series and Enhanced concatenation readers accept MONOCHROME1 and MONOCHROME2
in 8- or 16-bit containers. The codestream precision may match the declared
stored or allocated bit count. The single SOF3 scan must use a zero point
transform and a defined Huffman DC table. The general syntax accepts
predictors 1–7 and the SV1 syntax requires predictor 1. The readers check
the frame size, compressed lengths and scan markers and preserve the
stored sample values. When a restart interval is declared, it must span
whole scan rows. The reader checks the restart marker count and cyclic
order before decoding.

For color, both syntaxes accept unsigned RGB with Planar Configuration
0 and a single interleaved scan with 1 × 1 component sampling. The reader
checks channel order, the scan selectors, and color markers. It outputs
the stored values, including with row restart intervals. For 9–16 stored
bits, the output uses UInt16 components and retains the declared precision.
The SOF3 precision may match the stored or allocated bit count. Connect
**SimpleITK to OpenCV** and select **rgb** to inspect a plane without
reducing its precision. YCbCr and separate-component lossless scans remain
coverage items.
[JPEG Lossless examples](<../examples/Optional packages/pydicom/jpeg_lossless_sv1/README.md>) ·
[DICOM JPEG transfer syntaxes](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_A.4.html#sect_A.4.1) ·
[JPEG restart and prediction rules](https://www.w3.org/Graphics/JPEG/itu-t81.pdf#page=136) ·
[pydicom JPEG Lossless SV1 decoder](https://pydicom.github.io/pydicom/stable/reference/generated/pydicom.pixels.decoders.JPEGLosslessSV1Decoder.html).

For JPEG-LS and JPEG 2000, install `.[dicom-compression,simpleitk]`
in the app environment. The existing `dicom-jpegls` extra installs the same
GDCM dependency. The reader checks the codestream's dimensions and precision
against the DICOM header before decoding. **Maximum encoded MiB** applies
to the sum of the selected frame's fragments.
Multiframe files with split fragments need a Basic Offset Table. Extended
Offset Tables and empty tables with a single fragment per frame are supported.
The multi-frame volume, classic series, and Enhanced concatenation readers
support both codecs.
[DICOM JPEG-LS transfer syntax](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_A.4.3.html) ·
[pydicom decoder plugins](https://pydicom.github.io/pydicom/stable/guides/plugin_table.html).

JPEG-LS Near-Lossless (`1.2.840.10008.1.2.4.81`) supports one monochrome
scan with full-range `MAXVAL`. The reader checks the codestream's `NEAR`
value against the sample precision and permits zero for exact encoding under
the same UID. The blocks emit reconstructed stored values and preserve any
DICOM-declared compression history. For signed images, the encoder must
keep original sample values at least `NEAR` units away from the ends of
the signed range to uphold the absolute error bound.
[Near-Lossless MRI example](<../examples/Optional packages/pydicom/jpeg_ls/README.md>) ·
[DICOM JPEG-LS transfer syntaxes](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_A.4.3.html) ·
[pydicom signed sample bounds](https://pydicom.github.io/pydicom/stable/guides/encoding/jpeg_ls.html).

The JPEG 2000 Lossless Only transfer syntax (`1.2.840.10008.1.2.4.90`)
requires reversible 5/3 coding and unquantized coefficients. The general
JPEG 2000 transfer syntax (`1.2.840.10008.1.2.4.91`) accepts reversible
coding and irreversible 9/7 coding with explicit per-sub-band quantization.
Reversible coding under `.91` can also carry truncated data. Each frame can
have up to 4,096 tiles, 32 ordered parts per tile, and 32 quality layers.
The reader decodes all included layers and emits reconstructed stored values.
The codestream uses zero image
and tile origins and can declare custom precinct sizes for each resolution.
Each tile may override the main coding style and quantization defaults in
its first part header. The effective coding must satisfy the transfer syntax,
and the quantization table must match the tile's decomposition levels.
The reader caps the combined packet count of tiles with custom precincts
at 1,048,576 per frame.
Multipart tiles must declare
their part count in each part header or supply it through a complete tile-length
table (TLM). The reader checks that every table entry matches the tile index
and part length before decoding. TLM entries can omit tile indices for an
in-order stream with one part per tile. Parts from different tiles may
interleave. Patient-space origin comes from the DICOM metadata.
See the [tiled JPEG 2000 MRI example](<../examples/Optional packages/pydicom/jpeg_2000/README.md>).
[DICOM JPEG 2000 transfer syntaxes](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_A.4.4.html) ·
[JPEG 2000 core coding system](https://www.itu.int/dms_pubrec/itu-t/rec/t/T-REC-T.800-202407-I%21%21TOC-HTM-E.htm).

Install `.[dicom-htj2k,simpleitk]` to read **HTJ2K Lossless Only**
(`1.2.840.10008.1.2.4.201`) and **HTJ2K Lossless RPCL**
(`1.2.840.10008.1.2.4.202`). The supported layouts are monochrome,
HT-only, reversible and single-set, with one tile and one quality layer
per frame. The `.201` profile uses one tile part and retains compatibility
with earlier files that split a frame across DICOM fragments. The `.202`
profile requires one fragment per frame, RPCL progression, a tile-length
table, and a base-resolution width or height of at most 64 pixels. It
accepts up to 32 ordered tile parts. The frame, volume, classic series, and
Enhanced concatenation readers return full-resolution samples.

The general **HTJ2K** transfer syntax (`1.2.840.10008.1.2.4.203`) accepts
reversible codestreams and irreversible codestreams with explicit quantization
steps for each sub-band. The supported layout uses one DICOM fragment, one tile,
one tile part, and one quality layer per frame. Decoded values from irreversible
compression can differ from the original. When present, **Header** and **Planes**
report the dataset's `compression_history`, including the declared lossy status,
method, and ratio. These DICOM attributes describe the image's compression history.
See the [HTJ2K MRI examples](<../examples/Optional packages/pydicom/htj2k/README.md>).
[DICOM JPEG 2000 and HTJ2K transfer syntaxes](https://dicom.nema.org/Medical/Dicom/current/output/chtml/part05/sect_A.4.4.html) ·
[DICOM RPCL requirements](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_10.18.html).

<a id="assemble-a-native-multi-frame-volume"></a>

## Assemble a multi-frame volume

Add **Optional packages → pydicom → Assemble a DICOM multi-frame volume**
(`input.pydicom_volume`). Select one Part 10 file containing 2–2,048
frames. It accepts the native integer, RLE, JPEG Baseline, JPEG Lossless,
JPEG-LS, JPEG 2000, and HTJ2K layouts listed above.
The block sorts the planes along the patient-space normal
and derives Z spacing from their centers. It checks in-plane sampling and
slice origins against the regular grid using **Position tolerance mm**.
Duplicate positions, drifting origins, irregular spacing, and mixed stack
or time indices are rejected. Varying declared dimension indices must describe
slice position. **Maximum volume MiB** caps the decoded stack size.
**Maximum encoded frame MiB** and **Maximum encoded volume MiB** are checked
against the fragment lengths before compressed pixel data is read. The reader
then decodes one frame at a time into the physical Z order.
[DICOM RLE encapsulation](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_A.4.2.html) ·
[DICOM functional groups](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.16.2.html).

**Image** is a SimpleITK volume of monochrome samples or RGB vectors
on the checked LPS grid. The decoded byte budget counts all
three RGB components.
**Header** reports the instance and transfer syntax. **Info** records the
geometry and identifiers. **Planes** maps each output Z index to its
one-based source frame and preserves per-frame rescale, display, and geometry
metadata. Wire monochrome images to **Review a medical volume plane** for display.
This block assembles frames within one file. Use **Assemble an Enhanced
DICOM concatenation** for a volume split across Enhanced instances.

## Assemble an Enhanced DICOM concatenation

Add **Optional packages → pydicom → Assemble an Enhanced DICOM
concatenation** (`input.pydicom_concatenation`). Wire the inventory's
**Selected** output to the block and set both **Directory** fields to the
folder containing the parts. Leave **Concatenation uid** blank if there
is only one candidate. When the catalog lists several candidates, enter
the desired UID. Set **Expected parts** when the files omit both a part
total and a total frame count.

The reader checks declared totals, part numbers, frame offsets, shared
functional groups, dimensions and source identities. It assembles up to
2,048 frames on one regular patient grid. Monochrome parts may mix native
and RLE, JPEG Baseline, JPEG Lossless, JPEG-LS, JPEG 2000, or HTJ2K with
matching stored sample layouts. Matching interleaved native RGB and JPEG
Lossless RGB parts can share a stack. JPEG Baseline color parts require
matching source photometric interpretations.
Separate limits apply to the decoded volume and compressed data.
[DICOM concatenations and stacks](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.16.2.html#sect_C.7.6.16.2.2.4).

**Planes** maps each output Z index back to the filename, part number,
one-based local frame and one-based concatenation frame. **Info** contains
the concatenation and source SOP Instance UIDs and the physical grid.
See the [two-part PROTEAS example](<../examples/Optional packages/pydicom/enhanced_concatenation/README.md>).

## Assemble a classic series from stored samples

Add **Optional packages → pydicom → Assemble a classic DICOM series**
(`input.pydicom_series`). Connect the inventory's **Selected**
output and set the same **Directory** on both blocks. The reader accepts
2–2,048 classic single-frame files. A monochrome selection can mix native,
RLE, JPEG Baseline, JPEG Lossless, JPEG-LS, JPEG 2000, and HTJ2K files
when their stored sample layouts match. The same layout check lets a
color selection mix interleaved native RGB and JPEG Lossless RGB. A JPEG
Baseline color selection requires matching source photometric interpretations.
The reader checks that
the listed files match the manifest, share a valid Frame of Reference UID,
and form a regular patient grid. It also checks position, orientation,
sample layout, and temporal or echo indices before reading the voxel data.
**Maximum encoded frame MiB** bounds each compressed slice and **Maximum
encoded volume MiB** caps the combined compressed payload before any pixels
are decoded. **Maximum volume MiB** applies to the complete decoded stack.
[DICOM Frame of Reference Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.4.html).

**Image** contains monochrome stored integers or RGB vectors. **Planes** maps each
output Z index to its source file and SOP Instance UID, and reports declared
rescale and display metadata. **Info** contains the volume geometry and
series identity. The GDCM **Read DICOM series** block is also available for
pipelines that need the decoded modality-rescaled values.

Try the [PROTEAS examples](<../examples/Optional packages/pydicom/README.md>).
For a classic single-frame series, use
[Read DICOM series](simpleitk.md#read-a-dicom-series).
