# ZBar barcode reading

Install the optional ZBar extra with `python -m pip install ".[zbar]"`,
then open [zbar_reading.json](zbar_reading.json) and run. The first reader
finds the QR, rotated Code 128, and two retail symbols. The second reader
selects UPC-A and returns its twelve-digit value.

| Symbol | Expected text |
| --- | --- |
| QR | `ZBAR-QR-42` |
| Code 128 | `LOT-042` |
| EAN-13 | `5901234123457` |
| Explicit UPC-A | `036000291452` |

On the verified Windows runtime, the all-formats reader reports the UPC-A
symbol as EAN-13 with a leading zero. The Code 128 orientation is **RIGHT**
when the native library reports orientation. See each block's **Codes**
for decoded bytes, polygon, and quality. Its **Overlay** shows text and
location on the source image.

The chart is original and distributed under the repository's MIT license.
[build_example.py](build_example.py) recreates it and the graph in a fresh
folder using the `barcodes` extra for ZXing encoding.
