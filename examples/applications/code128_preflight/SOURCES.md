# Code 128 example image sources

**UPS Synthetic Shipping Label Dataset**, Dynamsoft, 2025, creator G
(Dynamsoft). The label photographs are available under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Pinned dataset](https://github.com/Dynamsoft/datasets-from-dynamsoft/tree/ba77c0c64aedddb4553c91ca7e9db46e1ab86af7/UPS-Synthetic-Labels)

The two JPEGs are byte-for-byte copies of the resized `IMG_8745.jpg` and
`IMG_8747.jpg` in the [shipping label example](../shipping_label_barcodes/README.md#dataset-credit).
That example lists the original and resized image hashes. These are
photographs of synthetic labels, with payloads from the publisher annotations.

- The low-contrast control crops rows 505–1079 and columns 170–1249 from
  the resized `IMG_8745.jpg` and applies the pixel transform
  `round(0.26 × value + 90)` to each color channel.
- The quiet-zone control crops rows 850–1071 and columns 241–1219 of that
  same photo, clipping the light margin next to the tracking symbol.
- The no-symbol control is a generated blank image.

The two photo derivatives retain CC BY 4.0. The quality settings and results
come from this example, and the dataset supplies decoded content labels.

The [consecutive scan controls](scan_run_provenance.json) use the resized
`IMG_8745.jpg` and the same crop as the low-contrast control. The edits apply
`round(0.33 × value + 85)` only within the recorded crop-relative row slices
and columns 80–909. Both derivatives retain CC BY 4.0.
