# Barcode reading

The standard toolbox includes OpenCV QR and linear barcode readers. The
optional ZXing and ZBar backends extend format and reporting choices.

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

Open the [Data Matrix example](../examples/applications/datamatrix_reading/datamatrix_reading.json), or run it
from the repository root with:

```powershell
opencv-dataflow-run examples/applications/datamatrix_reading/datamatrix_reading.json
```

The example loads a generated Data Matrix, reads its lot code and checks for
the exact value `LOT-0042`. For your own graph, add **Inspection > Code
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

## ZBar

Install the optional adapter with `python -m pip install ".[zbar]"`. On
Windows, the upstream pyzbar wheel includes its native library. Other
platforms need the ZBar shared library installed separately.

Add **Inspection > Code reading > Read barcodes (ZBar)**. Choose the
default native formats or select a specific QR, Code 128, Code 39, Code 93,
Codabar, Interleaved 2 of 5, EAN, UPC, ISBN, or DataBar format. The native
defaults can report UPC-A as EAN-13 with a leading zero. Select **UPCA**
to request the twelve-digit representation. Masks and regions keep the
geometry in the source image grid.

**Codes** contains the native symbol type, text, support polygon, and
`bytes_hex` from the decoder. ZBar can normalize the encoded data before
returning bytes. The text field decodes UTF-8 and escapes invalid bytes.
**Quality** is ZBar's relative ranking value. Orientation is available when
the library reports it. The overlay uses the native polygon and shows
geometric axes when the support spans a two-dimensional area.

[Runnable comparison chart](<../examples/opencv tools/zbar_reading/README.md>)
· [pyzbar runtime and output fields](https://github.com/NaturalHistoryMuseum/pyzbar)
