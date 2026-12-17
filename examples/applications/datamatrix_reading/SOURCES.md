# Image and annotation sources

The photographs and annotations are from Dynamsoft Corporation's **Skewed
Data Matrix** dataset. Copyright © 2026 Dynamsoft Corporation.
[Source directory at the pinned revision](https://github.com/Dynamsoft/datasets-from-dynamsoft/tree/12ab5aa7cc0f9070242c5c9f707d1b54f618bc80/skewed-datamatrix) ·
[Publisher's license notice](https://github.com/Dynamsoft/datasets-from-dynamsoft/blob/12ab5aa7cc0f9070242c5c9f707d1b54f618bc80/LICENSE) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The four JPEG derivatives retain their publisher filenames. Decode the raw
3072 × 4096 pixel grid, ignoring EXIF orientation. Apply OpenCV area resizing
to 1800 × 2400 and write JPEG at quality 94. The bundled files omit camera
metadata. The lower-resolution branch reduces these images again to
1050 × 1400 with area resampling at runtime.

[photo_annotations.json](photo_annotations.json) records the SHA-256 of each
original and prepared image and the original publisher annotation file. It
keeps only the selected photos' Data Matrix payloads and four annotated
corners, scaled to the 1800 × 2400 replay grid. For each coordinate the
conversion is `(coordinate + 0.5) × 1800 / 3072 − 0.5`. The guided graph
uses the recorded corners for `case-224` in sorted contour order. It maps them
to a 256 × 256 symbol square inside a 320 × 320 crop.

The tiled branch reads windows of the same 1800 × 2400 pixels at runtime.
The publisher annotations are used for offline scoring through
`tests/test_code_readers.py`. Tile positions and decoded results come from the
image and reader settings.

The separate `datamatrix_lot.png` is an original generated control.
