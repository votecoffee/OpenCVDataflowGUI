# Barcode reading

The standard toolbox includes OpenCV QR and linear barcode readers. Install
the optional backend for Data Matrix, Code 128, PDF417 and more symbologies.

**Read QR codes** has a Backend dropdown for standard or ArUco finder detection,
with the standard default preserved for existing programs. Both support single
and multi decoding; curved mode requires standard. All native ArUco finder/QR
parameters are exposed, with corner-refinement enum choices and validated limits.
Try the [six backend comparisons](<../examples/opencv tools/qr_backends/README.md>)
and read the [QR contracts](qr-backends.md) for selection, image depth, graphics
and module-grid behavior. Backend reads and candidate ordering can differ.

For a multipart payload, use **Read structured-append QR** with a scene or a
batched image group. It verifies actual fragment headers, counts, unique indices,
raw codeword integrity and payload parity before emitting full text. An optional
expected SHA256 distinguishes known payloads that share QR's eight-bit parity.
See [contracts and rejection cases](qr-structured-append.md).

```powershell
python -m pip install -e ".[barcodes]"
```

Open the [Data Matrix example](../examples/applications/datamatrix_reading/project.json), or run it
from the repository root with:

```powershell
opencv-dataflow-run examples/applications/datamatrix_reading/project.json --all-images
```

The example compares two image sizes on the same four photographed sheets.
[Guided recovery and a generated lot control](../examples/applications/datamatrix_reading/README.md)
show exact payload verification. For your own graph, add **Inspection > Code
reading > Read barcodes (ZXing)** and choose the expected format or a format
group. The block defaults to Data Matrix. Optional masks and regions
restrict the search while retaining coordinates in the original image.
Keep the symbol and its quiet zone inside the selection.

Valid reads report text, symbology, the AIM identifier reported by the
backend, raw payload bytes in hexadecimal, content type, orientation and
corners. The default HRI text mode formats GS1 human-readable text. Use the
raw bytes when the application must preserve payload encoding. **Verify
decoded text** accepts the `codes` output.

OpenCV QR, OpenCV linear, and ZXing readers can draw the decoded text, symbol
outline, and two pose axes centered on each valid code. The axes follow the
detected symbol edges. The **Draw overlay** setting controls the reader's
image output. The same objects are available as **Result graphics** and appear
on matching filmstrip images when result graphics are enabled. Display labels
may shorten long payloads or escape non-ASCII characters. The `codes` output
keeps the complete decoded value.

**Read QR codes** also emits **Rectified** when exactly one symbol decodes
and OpenCV returns its binary module image. This small image has its own grid
and keeps the camera ticket. Use **Overlay** or **Codes** for camera-space
geometry. With zero or multiple decoded symbols, Rectified emits no image.

Enable **Report decode errors** to collect invalid detections separately.
They do not satisfy the minimum read count or enter the valid codes list.
The reader decodes and reports backend errors. Barcode quality grading and
validation under production lighting and optics remain separate work.
See the [ZXing-C++ Python wrapper](https://github.com/zxing-cpp/zxing-cpp/tree/master/wrappers/python)
and [OpenCV barcode tutorial](https://docs.opencv.org/5.0/tutorials/objdetect/barcode_detect_and_decode/barcode_detect_and_decode.html).

## Verify quantities and placement

Connect the reader's `codes` output to **Verify barcode manifest**. Set
**Required counts** to the exact payload-to-quantity map, or connect a ticketed
recipe to `manifest` to override those counts. The **Unlisted** setting controls
whether additional payloads fail the inspection.

Set **Placements** to add up to 32 named boxes. An empty list keeps the
quantity-only behavior.

```json
[
  {"name": "Routing", "text": "CA 859 2-40", "rectangle": [65, 20, 920, 200]},
  {"name": "Tracking", "text": "1Z33344N5051525354", "rectangle": [65, 347, 920, 200]}
]
```

A box uses `[x, y, width, height]` in the reader's image grid. Boxes may share
an edge. The intersection of the decoded quadrilateral's diagonals determines
which box owns the read, with the left and top edges included. Teach in the
same view used for decoding. Use a registered image as the reader's input when
the part can move. Each box requires one read with the exact expected text.
Outside reads still count toward the quantity and unlisted checks. Missing,
wrong or multiple reads in a box fail placement. A rectangle beyond the image,
a missing coordinate frame or an invalid read location also fails placement.

`match_fraction` measures quantities. Use `passed` or connect `report` to
**Final ticket judgment** for the combined result. **Expected positions**
graphics mark each checked box on the reader's frame. The
[photographed shipping-label project](../examples/applications/barcode_placement/README.md)
demonstrates two equal inventories with different placement verdicts.

## Verify printed text and OCR confidence

Connect the decoded barcode and the independent OCR **Text** result to
**Compare printed text with barcode**. Expose its **Words** input and
connect **Words** from the same Tesseract read to require an inclusive
**Minimum word confidence** on the 0–1 score scale. Zero leaves the
confidence check disabled. Aim to retain the words you want reviewed
with a lower recognizer-side **Minimum confidence**, which uses a
0–100 setting.

The report distinguishes matching text from the final acceptance
decision. Missing or inconsistent word evidence leaves the confidence
unavailable. Low-scoring words in an exact read are outlined in amber.
Use the score cutoff with representative labels and recognition settings.
[Photographed tracking-label replay](../examples/applications/label_text_verification/README.md#check-confidence-on-an-exact-read)

## Code 128 adjacent scan failures

Connect the camera image and the same-ticket Code 128 reads to **Code 128
quality preflight**. **Minimum passing scan fraction** checks the overall number
of successful profiles. **Maximum rejected scan run** separately checks how
many neighboring scanlines fail in the middle half of a symbol. The run limit
includes both measured failures and unavailable profiles. A passing scan ends
the run, and `-1` disables this additional judgment.

The report includes the longest rejected run and its separate pass status.
An over-limit run marks the affected lines on the original image. Retune the
limit if scan spacing changes. The
[photographed Code 128 replay](../examples/applications/code128_preflight/README.md#reject-adjacent-weak-scanlines)
demonstrates two readable controls with the same passing fraction and different verdicts.

## Data Matrix camera-image preflight

Connect the original 8-bit camera image to **Read barcodes (ZXing)** and
**Data Matrix quality preflight**, then connect the reader's `codes` output to
preflight. The reader supplies oriented corners and a `module_grid` in
`[rows, columns]` order when the backend reports it. Keep the record and
image on the same ticket and coordinate grid. The preflight accepts up to
16 decoded records. Use the decoder's region or select a case-sensitive text
prefix when inspecting a particular label.

The block samples the centers of the outer modules in perspective, taking a
median over nine points per cell. It compares the dark and light cell medians
on the 0–1 scale, checks the solid and alternating outer edges, and estimates
pitch using the smallest of the four mean edge pitches. It measures how
much of the one-module margin is visible and what fraction of the visible
cells are light. A clipped margin and a visible dark margin have separate
failure codes. The polarity setting defines the expected background and
symbol colors. Use `report` for the ticket verdict and `overlay` for review.

**Minimum clock pair contrast** checks every adjacent light and dark
pair along the oriented top and right alternating edges. It measures
the signed difference between the expected light and dark modules on
the 0–1 image scale. A reversed pair gives a negative value. The
optional lower limit defaults to zero, which disables that judgment.
The `clock_pair_contrast` report gives each edge's weakest pair in
zero-based module coordinates and lists pairs below the limit. The
overlay marks those pairs in camera coordinates.

The [photographed preflight example](../examples/applications/datamatrix_preflight/README.md)
shows three reads with the same payload and different preflight verdicts.
These are camera-image diagnostics on the outer pattern and margin.
Formal ISO/IEC 15415 grades require calibrated 2D barcode verification.
[GS1 DataMatrix guide](https://www.gs1ca.org/documents/standards/GS1-DataMatrix-Introduction-and-technical-overview-v.pdf) ·
[GS1 2D verification guide](https://www.gs1.org/docs/barcodes/2D_Barcode_Verification_Process_Implementation_Guideline.pdf)
