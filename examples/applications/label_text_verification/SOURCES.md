# Tracking-label sources

**UPS Synthetic Shipping Label Dataset**, creator G (Dynamsoft), 2025.
[Pinned dataset](https://github.com/Dynamsoft/datasets-from-dynamsoft/tree/ba77c0c64aedddb4553c91ca7e9db46e1ab86af7/UPS-Synthetic-Labels)
and [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

The four JPEGs are unchanged copies of the resized photographs in the
[shipping-label example](../shipping_label_barcodes/README.md#dataset-credit).
That example records original and resized SHA-256 values and the publisher
barcode payload annotations. The three PNG derivatives use `IMG_8745.jpg`
and crop rows 470–1159 and columns 190–1179 after editing. The missing-print
control paints over the printed field with a light solid fill. The mismatch
control draws a new final digit `9` in the same field. The missing-code
control covers only the tracking symbol. The photo derivatives retain
CC BY 4.0.

The bundled `eng.traineddata` is copied from the
[repository's Tesseract example](<../../Optional packages/Tesseract/README.md#tesseract-runtime>),
which pins the unchanged `tessdata_fast` 4.1.0 file. The SHA-256 is
`7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`.
[Apache 2.0 license for the language data](assets/tessdata/LICENSE-APACHE-2.0.txt).

The word-confidence control applies a Gaussian blur with sigma 1.8 to a
rectangle enclosing the printed line on `IMG_8745.jpg`, then uses the
same crop window as the other derivatives. The
[edit record](word_confidence_provenance.json) pins the source, blur
rectangle and derivative hash. The control retains CC BY 4.0.
