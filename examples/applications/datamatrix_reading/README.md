# Data Matrix reading on photographed sheets

Install the optional `barcodes` extra, open [project.json](project.json), and
choose **Run all**. The same four photos go through the ZXing-C++ **Data Matrix**
reader at two image sizes. Select either reader in **Results** to compare
decoded text, symbol outlines, and pose arrows. The filmstrip shows the larger
branch's overlays and keeps the original filenames as tickets.

```powershell
python -m pip install -e ".[barcodes]"
opencv-dataflow-run examples/applications/datamatrix_reading/project.json --all-images
```

## Review reads against the publisher's annotations

| Photograph (filename suffix) | Annotated symbols | Matched at 2400 px | Matched at 1400 px |
| --- | ---: | ---: | ---: |
| `081831.jpg` | 15 | 11 | 7 |
| `082054.jpg` | 30 | 22 | 10 |
| `082339.jpg` | 56 | 24 | 2 |
| `082513.jpg` | 23 | 15 | 14 |
| Total | 124 | 72 | 33 |

A match requires the same payload and polygon intersection over union of at
least 0.50, with each symbol paired at most once. The larger branch emitted one
additional read on `082339.jpg` without a matching publisher entry under this
rule. The table describes this four-image replay with ZXing-C++ 3.1.1. A green
reader status means it met the saved minimum of one read. Check the comparison
table when evaluating coverage.

## Recover a particular symbol

Open [guided_read.json](guided_read.json) and choose **Run once**. The whole-frame
scan of `082339.jpg` misses `case-224`. **Rectify the taught symbol corners**
uses a saved quadrilateral from the publisher annotation to square up that
position. The isolated reader obtains `case-224`, and **Verify the guided
payload** checks the exact text. This workflow is suitable for a fixed view
with a known label location. A moving label needs a fresh pose or quadrilateral.

[synthetic_lot.json](synthetic_lot.json) retains the original generated
`LOT-0042` control. See the [image credits and preparation](SOURCES.md).
