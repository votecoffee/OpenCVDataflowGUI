# Data Matrix reading on photographed sheets

Install the optional `barcodes` extra, open [project.json](project.json), and
choose **Run all**. The same four photos go through the ZXing-C++ **Data Matrix**
reader at two image sizes and through a follow-up tile search. Select a reader
in **Results** to compare decoded text, symbol outlines, and pose arrows. The
filmstrip shows the combined full-resolution reads in the source image and
keeps the original filenames as tickets. Green outlines mark whole-frame
reads. Amber marks the reads added by the tile search.

```powershell
python -m pip install -e ".[barcodes]"
opencv-dataflow-run examples/applications/datamatrix_reading/project.json --all-images
```

## Review reads against the publisher's annotations

| Photograph (filename suffix) | Annotated | 1400 px frame | 2400 px frame | 2400 px + tiles |
| --- | ---: | ---: | ---: | ---: |
| `081831.jpg` | 15 | 7 | 11 | 11 |
| `082054.jpg` | 30 | 10 | 22 | 23 |
| `082339.jpg` | 56 | 2 | 24 | 31 |
| `082513.jpg` | 23 | 14 | 15 | 18 |
| Total | 124 | 33 | 72 | 83 |

A match requires the same payload and polygon intersection over union of at
least 0.50, with each symbol paired at most once. Both full-resolution branches
emitted one read on `082339.jpg` without a matching publisher entry under this
rule. The table describes this four-image replay with ZXing-C++ 3.1.1. A green
reader status means it met the saved minimum of one read. Check the comparison
table when evaluating coverage.

The combined reader first scans the whole image, then scans a 4×4 grid with
128 px of context beyond each tile's edges. It maps every tile outline back
to the source pixels. A repeat with the same format and payload bytes is
suppressed when its outline overlaps a retained outline by at least 0.50 IoU.
Separate symbols with identical payloads remain readable. Set **Tile rows**
and **Tile columns** to 1 for one full-frame search. Extra scans increase
processing time. Tune the grid and margin using representative captures.

On **Recover extra reads with overlapping tiles**, open **search_report** in
Results to see how many reads each pass kept and how many overlapping reads
were suppressed. A recovered code record includes the source-pixel tile
rectangle as `recovery_tile` in `[x, y, width, height]` order. The saved example
submits 4.32 million pixels for the full frame and another 8.14 million across
16 windows. Overlapping pixels count each time they are sent to the decoder.
Tiles entirely outside an active mask or region are skipped. The report
counts submitted pixels and excludes decoder-internal reads and timing.

The recovered codes also have their own **tile recoveries** result-graphics
layer for use when composing overlays in a downstream block.

## Recover a particular symbol

Open [guided_read.json](guided_read.json) and choose **Run once**. The whole-frame
scan of `082339.jpg` misses `case-224`. **Rectify the taught symbol corners**
uses a saved quadrilateral from the publisher annotation to square up that
position. The isolated reader obtains `case-224`, and **Verify the guided
payload** checks the exact text. This workflow is suitable for a fixed view
with a known label location. A moving label needs a fresh pose or quadrilateral.

[synthetic_lot.json](synthetic_lot.json) retains the original generated
`LOT-0042` control. See the [image credits and preparation](SOURCES.md).
